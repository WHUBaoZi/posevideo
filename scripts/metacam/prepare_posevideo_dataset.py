#!/usr/bin/env python3
import argparse
import bisect
import json
import math
import shutil
import statistics
import subprocess
from pathlib import Path

import cv2
import numpy as np


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open() as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def ffprobe(video: Path) -> dict:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=width,height,avg_frame_rate,nb_read_frames,duration",
            "-of",
            "json",
            str(video),
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    return json.loads(result.stdout)["streams"][0]


def nearest_row(rows: list[dict], timestamps: list[int], target: int) -> tuple[dict, int]:
    index = bisect.bisect_left(timestamps, target)
    candidates = [i for i in (index - 1, index) if 0 <= i < len(rows)]
    best = min(candidates, key=lambda i: abs(timestamps[i] - target))
    return rows[best], abs(timestamps[best] - target)


def estimate_clock_offset_ns(camera_times: list[int], codec_times: list[int]) -> tuple[int, list[int]]:
    pair_count = min(len(camera_times), len(codec_times))
    if pair_count == 0:
        raise ValueError("Cannot estimate clock offset from empty timelines")
    offsets = [camera_times[index] - codec_times[index] for index in range(pair_count)]
    offset = int(statistics.median(offsets))
    residuals = [abs(value - offset) for value in offsets]
    return offset, residuals


def rotation_to_quaternion(rotation: np.ndarray) -> np.ndarray:
    trace = float(np.trace(rotation))
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2
        quat = np.array(
            [
                (rotation[2, 1] - rotation[1, 2]) / s,
                (rotation[0, 2] - rotation[2, 0]) / s,
                (rotation[1, 0] - rotation[0, 1]) / s,
                0.25 * s,
            ]
        )
    else:
        axis = int(np.argmax(np.diag(rotation)))
        if axis == 0:
            s = math.sqrt(1.0 + rotation[0, 0] - rotation[1, 1] - rotation[2, 2]) * 2
            quat = np.array(
                [
                    0.25 * s,
                    (rotation[0, 1] + rotation[1, 0]) / s,
                    (rotation[0, 2] + rotation[2, 0]) / s,
                    (rotation[2, 1] - rotation[1, 2]) / s,
                ]
            )
        elif axis == 1:
            s = math.sqrt(1.0 + rotation[1, 1] - rotation[0, 0] - rotation[2, 2]) * 2
            quat = np.array(
                [
                    (rotation[0, 1] + rotation[1, 0]) / s,
                    0.25 * s,
                    (rotation[1, 2] + rotation[2, 1]) / s,
                    (rotation[0, 2] - rotation[2, 0]) / s,
                ]
            )
        else:
            s = math.sqrt(1.0 + rotation[2, 2] - rotation[0, 0] - rotation[1, 1]) * 2
            quat = np.array(
                [
                    (rotation[0, 2] + rotation[2, 0]) / s,
                    (rotation[1, 2] + rotation[2, 1]) / s,
                    0.25 * s,
                    (rotation[1, 0] - rotation[0, 1]) / s,
                ]
            )
    return quat / np.linalg.norm(quat)


def quaternion_to_rotation(quat: np.ndarray) -> np.ndarray:
    x, y, z, w = quat
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def slerp(first: np.ndarray, second: np.ndarray, amount: float) -> np.ndarray:
    dot = float(np.dot(first, second))
    if dot < 0:
        second = -second
        dot = -dot
    if dot > 0.9995:
        result = first + amount * (second - first)
        return result / np.linalg.norm(result)
    angle = math.acos(np.clip(dot, -1.0, 1.0))
    return (
        math.sin((1.0 - amount) * angle) / math.sin(angle) * first
        + math.sin(amount * angle) / math.sin(angle) * second
    )


def interpolate_pose(
    poses: list[dict],
    pose_times: list[int],
    target_ns: int,
    max_gap_ns: int,
) -> tuple[np.ndarray, int] | None:
    right = bisect.bisect_left(pose_times, target_ns)
    if right == 0 or right >= len(poses):
        return None
    left = right - 1
    before = poses[left]
    after = poses[right]
    if not before.get("tracking") or not after.get("tracking"):
        return None
    t0, t1 = pose_times[left], pose_times[right]
    if t1 - t0 > max_gap_ns:
        return None
    amount = (target_ns - t0) / (t1 - t0)
    first = np.asarray(before["transform_matrix"], dtype=np.float64)
    second = np.asarray(after["transform_matrix"], dtype=np.float64)
    matrix = np.eye(4)
    matrix[:3, 3] = first[:3, 3] * (1.0 - amount) + second[:3, 3] * amount
    quaternion = slerp(
        rotation_to_quaternion(first[:3, :3]),
        rotation_to_quaternion(second[:3, :3]),
        amount,
    )
    matrix[:3, :3] = quaternion_to_rotation(quaternion)
    return matrix, min(target_ns - t0, t1 - target_ns)


def pose_delta(first: np.ndarray, second: np.ndarray) -> tuple[float, float]:
    translation = float(np.linalg.norm(second[:3, 3] - first[:3, 3]))
    relative = first[:3, :3].T @ second[:3, :3]
    cosine = np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0)
    return translation, math.degrees(math.acos(cosine))


def correct_pose_discontinuities(
    poses: list[dict],
    max_translation_m: float,
    max_rotation_deg: float,
) -> tuple[list[dict], list[dict]]:
    corrected = []
    events = []
    world_correction = np.eye(4)
    previous_matrix = None
    previous_timestamp = None
    for row in poses:
        raw_matrix = np.asarray(row["transform_matrix"], dtype=np.float64)
        matrix = world_correction @ raw_matrix
        if previous_matrix is not None:
            translation, rotation = pose_delta(previous_matrix, matrix)
            if translation > max_translation_m or rotation > max_rotation_deg:
                world_correction = previous_matrix @ np.linalg.inv(raw_matrix)
                matrix = world_correction @ raw_matrix
                events.append(
                    {
                        "timestamp_ns": row["timestamp_ns"],
                        "previous_timestamp_ns": previous_timestamp,
                        "raw_translation_jump_m": translation,
                        "raw_rotation_jump_deg": rotation,
                        "world_correction": world_correction.tolist(),
                    }
                )
        corrected_row = dict(row)
        corrected_row["transform_matrix"] = matrix.tolist()
        corrected.append(corrected_row)
        previous_matrix = matrix
        previous_timestamp = row["timestamp_ns"]
    return corrected, events


def sharpness_scores(video: Path) -> list[float]:
    capture = cv2.VideoCapture(str(video))
    scores = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        scores.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
    capture.release()
    return scores


def derive_intrinsics(session: dict, camera_frames: list[dict], width: int, height: int) -> dict:
    calibration = session.get("intrinsic_calibration")
    active = session.get("pre_correction_active_array") or session.get("active_array")
    crops = [row.get("crop_region") for row in camera_frames if row.get("crop_region")]
    crop = crops[len(crops) // 2] if crops else active
    if calibration and len(calibration) >= 4 and crop and len(crop) == 4:
        left, top, right, bottom = crop
        crop_width = right - left
        crop_height = bottom - top
        output_aspect = width / height
        crop_aspect = crop_width / crop_height
        if crop_aspect < output_aspect:
            effective_height = crop_width / output_aspect
            top += (crop_height - effective_height) / 2.0
            bottom = top + effective_height
        elif crop_aspect > output_aspect:
            effective_width = crop_height * output_aspect
            left += (crop_width - effective_width) / 2.0
            right = left + effective_width
        scale_x = width / (right - left)
        scale_y = height / (bottom - top)
        return {
            "fl_x": calibration[0] * scale_x,
            "fl_y": calibration[1] * scale_y,
            "cx": (calibration[2] - left) * scale_x,
            "cy": (calibration[3] - top) * scale_y,
            "effective_crop_region": [left, top, right, bottom],
            "source": "camera2_intrinsic_calibration_center_crop",
        }
    poses = load_jsonl(Path(session["_pose_path"]))
    samples = [row.get("texture_intrinsics") for row in poses if row.get("texture_intrinsics")]
    if not samples:
        raise ValueError("No usable Camera2 or ARCore intrinsics")
    sample = samples[len(samples) // 2]
    return {
        "fl_x": sample["fl_x"] * width / sample["width"],
        "fl_y": sample["fl_y"] * height / sample["height"],
        "cx": sample["cx"] * width / sample["width"],
        "cy": sample["cy"] * height / sample["height"],
        "source": "scaled_arcore_texture_intrinsics",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare a COLMAP/Nerfstudio dataset from PoseVideo.")
    parser.add_argument("capture", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--min-translation", type=float, default=0.03)
    parser.add_argument("--min-rotation", type=float, default=3.0)
    parser.add_argument("--max-interval", type=float, default=0.5)
    parser.add_argument("--sharpness-window", type=float, default=0.1)
    parser.add_argument("--max-pose-gap", type=float, default=0.1)
    parser.add_argument("--max-camera-delta", type=float, default=0.02)
    parser.add_argument("--max-pose-step-translation", type=float, default=0.35)
    parser.add_argument("--max-pose-step-rotation", type=float, default=18.0)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    root = args.capture.resolve()
    output = (args.output or root / "outputs" / "posevideo_dataset").resolve()
    if output.exists():
        if not args.force:
            raise SystemExit(f"Output exists: {output} (use --force)")
        shutil.rmtree(output)
    images_dir = output / "images"
    images_dir.mkdir(parents=True)

    video = root / "video" / "camera2_4k.mp4"
    poses = load_jsonl(root / "arcore_poses.jsonl")
    poses = sorted(poses, key=lambda row: row["timestamp_ns"])
    poses, relocalization_events = correct_pose_discontinuities(
        poses,
        args.max_pose_step_translation,
        args.max_pose_step_rotation,
    )
    pose_times = [row["timestamp_ns"] for row in poses]
    camera_frames = sorted(
        load_jsonl(root / "camera_frames.jsonl"),
        key=lambda row: row["sensor_timestamp_ns"],
    )
    camera_times = [row["sensor_timestamp_ns"] for row in camera_frames]
    video_frames = load_jsonl(root / "video_frames.jsonl")
    codec_times = [int(row["codec_pts_us"]) * 1000 for row in video_frames]
    clock_offset_ns, clock_offset_residuals_ns = estimate_clock_offset_ns(
        camera_times,
        codec_times,
    )
    if max(clock_offset_residuals_ns) > int(args.max_camera_delta * 1e9):
        raise SystemExit(
            "Camera2/MediaCodec clock offset is not stable: "
            f"max residual {max(clock_offset_residuals_ns) / 1e6:.3f}ms"
        )
    session = json.loads((root / "session.json").read_text())
    session["_pose_path"] = str(root / "arcore_poses.jsonl")
    stream = ffprobe(video)
    width, height = int(stream["width"]), int(stream["height"])
    if (width, height) != (3840, 2160):
        raise SystemExit(f"PoseVideo requires exact 3840x2160 input, got {width}x{height}")

    usable = []
    for index, video_frame in enumerate(video_frames):
        codec_ns = int(video_frame["codec_pts_us"]) * 1000
        corrected_codec_ns = codec_ns + clock_offset_ns
        camera_frame, camera_delta_ns = nearest_row(
            camera_frames,
            camera_times,
            corrected_codec_ns,
        )
        if camera_delta_ns > int(args.max_camera_delta * 1e9):
            continue
        sensor_ns = int(camera_frame["sensor_timestamp_ns"])
        pose_result = interpolate_pose(
            poses,
            pose_times,
            sensor_ns,
            int(args.max_pose_gap * 1e9),
        )
        if pose_result is None:
            continue
        matrix, pose_bracket_delta_ns = pose_result
        usable.append(
            {
                "index": index,
                "mp4_pts_sec": float(video_frame["mp4_pts_us"]) / 1e6,
                "codec_timestamp_ns": codec_ns,
                "corrected_codec_timestamp_ns": corrected_codec_ns,
                "sensor_timestamp_ns": sensor_ns,
                "camera_match_delta_ns": camera_delta_ns,
                "pose_bracket_delta_ns": pose_bracket_delta_ns,
                "matrix": matrix,
                "camera": camera_frame,
            }
        )
    if not usable:
        raise SystemExit("No video frames could be associated with Camera2 and ARCore timelines")

    selected = [usable[0]]
    last = usable[0]
    for row in usable[1:]:
        translation, rotation = pose_delta(last["matrix"], row["matrix"])
        elapsed = (row["sensor_timestamp_ns"] - last["sensor_timestamp_ns"]) / 1e9
        if (
            translation >= args.min_translation
            or rotation >= args.min_rotation
            or elapsed >= args.max_interval
        ):
            selected.append(row)
            last = row

    scores = sharpness_scores(video)
    if len(scores) < len(video_frames):
        video_frames = video_frames[: len(scores)]
    window_us = int(args.sharpness_window * 1e6)
    selected_indices = []
    for row in selected:
        center_us = int(row["mp4_pts_sec"] * 1e6)
        candidates = [
            candidate
            for candidate in usable
            if abs(int(candidate["mp4_pts_sec"] * 1e6) - center_us) <= window_us
            and candidate["index"] < len(scores)
        ]
        best = max(candidates or [row], key=lambda candidate: scores[candidate["index"]])
        if not selected_indices or best["index"] > selected_indices[-1]["index"]:
            best["sharpness"] = scores[best["index"]]
            selected_indices.append(best)

    selected_by_index = {row["index"]: row for row in selected_indices}
    capture = cv2.VideoCapture(str(video))
    written = []
    frame_index = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        row = selected_by_index.get(frame_index)
        if row is not None:
            filename = f"frame_{len(written):06d}.jpg"
            cv2.imwrite(str(images_dir / filename), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            row["filename"] = filename
            written.append(row)
        frame_index += 1
    capture.release()
    if not written:
        raise SystemExit("No selected video frames were decoded")

    intrinsics = derive_intrinsics(session, camera_frames, width, height)
    transform_frames = []
    metadata_frames = []
    previous = None
    for row in written:
        translation, rotation = (0.0, 0.0) if previous is None else pose_delta(previous, row["matrix"])
        relative_path = f"images/{row['filename']}"
        transform_frames.append(
            {"file_path": relative_path, "transform_matrix": row["matrix"].tolist()}
        )
        metadata_frames.append(
            {
                "file_path": relative_path,
                "image_timestamp_ns": row["sensor_timestamp_ns"],
                "arcore_timestamp_ns": row["sensor_timestamp_ns"],
                "codec_timestamp_ns": row["codec_timestamp_ns"],
                "corrected_codec_timestamp_ns": row["corrected_codec_timestamp_ns"],
                "camera_match_delta_ns": row["camera_match_delta_ns"],
                "pose_match_delta_ns": 0,
                "pose_interpolation_bracket_delta_ns": row["pose_bracket_delta_ns"],
                "delta_translation_m": translation,
                "delta_rotation_deg": rotation,
                "sharpness": row["sharpness"],
                "tracking_state": "TRACKING",
            }
        )
        previous = row["matrix"]

    transforms = {
        "camera_model": "OPENCV",
        "w": width,
        "h": height,
        "fl_x": intrinsics["fl_x"],
        "fl_y": intrinsics["fl_y"],
        "cx": intrinsics["cx"],
        "cy": intrinsics["cy"],
        "k1": 0.0,
        "k2": 0.0,
        "p1": 0.0,
        "p2": 0.0,
        "frames": transform_frames,
    }
    metadata = {
        "format": "posevideo_dataset_v1",
        "image_source": "posevideo_camera2_4k",
        "intrinsics_source": intrinsics["source"],
        "frames": metadata_frames,
    }
    report = {
        "format": "posevideo_extraction_report_v1",
        "source_capture": str(root),
        "video_width": width,
        "video_height": height,
        "encoded_frames": len(video_frames),
        "timeline_usable_frames": len(usable),
        "motion_candidates": len(selected),
        "selected_frames": len(written),
        "thresholds": {
            "min_translation_m": args.min_translation,
            "min_rotation_deg": args.min_rotation,
            "max_interval_sec": args.max_interval,
            "sharpness_window_sec": args.sharpness_window,
            "max_pose_gap_sec": args.max_pose_gap,
            "max_camera_delta_sec": args.max_camera_delta,
            "max_pose_step_translation_m": args.max_pose_step_translation,
            "max_pose_step_rotation_deg": args.max_pose_step_rotation,
        },
        "pose_relocalization_events": relocalization_events,
        "codec_to_camera_clock_offset_ns": clock_offset_ns,
        "clock_offset_index_residual_ms": {
            "max": max(clock_offset_residuals_ns) / 1e6,
            "median": float(np.median(clock_offset_residuals_ns)) / 1e6,
        },
        "camera_match_delta_ms": {
            "max": max(row["camera_match_delta_ns"] for row in written) / 1e6,
            "median": float(np.median([row["camera_match_delta_ns"] for row in written])) / 1e6,
        },
        "pose_bracket_delta_ms": {
            "max": max(row["pose_bracket_delta_ns"] for row in written) / 1e6,
            "median": float(np.median([row["pose_bracket_delta_ns"] for row in written])) / 1e6,
        },
        "intrinsics": intrinsics,
    }
    (output / "transforms.json").write_text(json.dumps(transforms, indent=2))
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2))
    (output / "extraction_report.json").write_text(json.dumps(report, indent=2))
    (output / "capture_report.json").write_text(
        json.dumps(
            {
                "format": "posevideo_prepared_capture_report_v1",
                "frame_count": len(written),
                "skipped_count": len(video_frames) - len(written),
                "source_capture": str(root),
            },
            indent=2,
        )
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
