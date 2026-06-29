#!/usr/bin/env python3
import argparse
import bisect
import json
import statistics
import subprocess
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open() as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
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
            "stream=width,height,avg_frame_rate,r_frame_rate,nb_read_frames,duration",
            "-of",
            "json",
            str(video),
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    streams = json.loads(result.stdout).get("streams", [])
    if not streams:
        raise ValueError(f"No video stream found in {video}")
    return streams[0]


def ratio(value: str) -> float:
    numerator, denominator = value.split("/", 1)
    return float(numerator) / float(denominator)


def estimate_clock_offset_ns(camera_times: list[int], codec_times: list[int]) -> tuple[int, list[int]]:
    pair_count = min(len(camera_times), len(codec_times))
    if pair_count == 0:
        raise ValueError("Cannot estimate clock offset from empty timelines")
    offsets = [camera_times[index] - codec_times[index] for index in range(pair_count)]
    offset = int(statistics.median(offsets))
    residuals = [abs(value - offset) for value in offsets]
    return offset, residuals


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate a raw PoseVideo capture.")
    parser.add_argument("capture", type=Path)
    args = parser.parse_args()

    root = args.capture.resolve()
    video = root / "video" / "camera2_4k.mp4"
    required = {
        "video": video,
        "poses": root / "arcore_poses.jsonl",
        "camera frames": root / "camera_frames.jsonl",
        "video frames": root / "video_frames.jsonl",
        "session": root / "session.json",
        "report": root / "capture_report.json",
    }
    missing = [f"{name}: {path}" for name, path in required.items() if not path.is_file()]
    if missing:
        for item in missing:
            print(f"ERROR: missing {item}")
        return 2

    try:
        session = json.loads(required["session"].read_text())
        report = json.loads(required["report"].read_text())
        poses = load_jsonl(required["poses"])
        camera_frames = load_jsonl(required["camera frames"])
        video_frames = load_jsonl(required["video frames"])
        stream = ffprobe(video)
    except (ValueError, json.JSONDecodeError, subprocess.CalledProcessError) as exc:
        print(f"ERROR: {exc}")
        return 2

    width = int(stream.get("width", 0))
    height = int(stream.get("height", 0))
    fps = ratio(stream.get("avg_frame_rate", "0/1"))
    decoded_count = int(stream.get("nb_read_frames") or 0)
    tracking = [row for row in poses if row.get("tracking") is True]
    pose_times = [row.get("timestamp_ns") for row in tracking if isinstance(row.get("timestamp_ns"), int)]
    camera_times = [
        row.get("sensor_timestamp_ns")
        for row in camera_frames
        if isinstance(row.get("sensor_timestamp_ns"), int)
    ]
    codec_times = [
        row.get("codec_pts_us") * 1000
        for row in video_frames
        if isinstance(row.get("codec_pts_us"), int)
    ]

    print(f"capture: {root}")
    print(f"video: {width}x{height} {fps:.3f}fps decoded_frames={decoded_count}")
    print(
        f"jsonl: poses={len(poses)} tracking={len(tracking)} "
        f"camera={len(camera_frames)} encoded={len(video_frames)}"
    )
    print(f"capture success: {report.get('success')}")
    photometric_policy = session.get("photometric_policy")
    if photometric_policy:
        print(f"photometric policy: {photometric_policy}")
    config = session.get("arcore_config") or {}
    print(
        "ARCore CPU/GPU/FPS: "
        f"{config.get('cpu_width')}x{config.get('cpu_height')} / "
        f"{config.get('texture_width')}x{config.get('texture_height')} / "
        f"{config.get('fps_min')}-{config.get('fps_max')}"
    )

    errors = []
    warnings = []
    expected = session.get("video") or {}
    if width != 3840 or height != 2160:
        errors.append(f"MP4 is {width}x{height}, expected exact 3840x2160")
    if not 29.0 <= fps <= 31.0:
        errors.append(f"MP4 frame rate is {fps:.3f}, expected about 30fps")
    if expected.get("width") != 3840 or expected.get("height") != 2160 or expected.get("fps") != 30:
        errors.append("session.json does not declare exact 3840x2160@30")
    if report.get("success") is not True:
        errors.append(f"capture_report reports failure: {report.get('errors')}")
    if not poses or not camera_frames or not video_frames:
        errors.append("one or more JSONL timelines are empty")
    if poses and len(tracking) < len(poses) * 0.8:
        warnings.append("less than 80% of recorded ARCore poses are TRACKING")
    if decoded_count and abs(decoded_count - len(video_frames)) > 2:
        warnings.append(
            f"decoded frame count differs from video_frames.jsonl by "
            f"{abs(decoded_count - len(video_frames))}"
        )
    if photometric_policy == "require_stable_ae_awb_lock_before_recording":
        unlocked = [
            row
            for row in camera_frames
            if row.get("ae_locked") is not True or row.get("awb_locked") is not True
        ]
        print(
            "photometric lock: "
            f"locked={len(camera_frames) - len(unlocked)}/{len(camera_frames)} "
            f"report_unlocked={report.get('unlocked_color_frame_count')}"
        )
        if unlocked:
            errors.append(f"{len(unlocked)} Camera2 frames were recorded without AE/AWB lock")
        if report.get("unlocked_color_frame_count") != 0:
            errors.append("capture report contains unlocked color frames")
        gains = [row.get("color_correction_gains") for row in camera_frames]
        gains = [row for row in gains if isinstance(row, list) and len(row) == 4]
        if gains:
            per_channel_range = [
                max(row[channel] for row in gains) - min(row[channel] for row in gains)
                for channel in range(4)
            ]
            print(
                "white-balance gain range: "
                + ", ".join(f"{value:.6f}" for value in per_channel_range)
            )
            if max(per_channel_range) > 0.02:
                warnings.append("white-balance gains changed despite AWB lock")

    if pose_times:
        print(f"ARCore tracking span: {(pose_times[-1] - pose_times[0]) / 1e9:.3f}s")
    if camera_times:
        print(f"Camera2 sensor span: {(camera_times[-1] - camera_times[0]) / 1e9:.3f}s")
    if codec_times and camera_times:
        clock_offset_ns, index_residuals_ns = estimate_clock_offset_ns(camera_times, codec_times)
        deltas_ms = []
        for timestamp in codec_times:
            corrected = timestamp + clock_offset_ns
            index = bisect.bisect_left(camera_times, corrected)
            candidates = [
                abs(camera_times[candidate] - corrected) / 1e6
                for candidate in (index - 1, index)
                if 0 <= candidate < len(camera_times)
            ]
            deltas_ms.append(min(candidates))
        print(f"estimated codec->Camera2 clock offset: {clock_offset_ns / 1e9:.9f}s")
        print(
            "clock-offset index residual ms: "
            f"median={statistics.median(index_residuals_ns) / 1e6:.4f} "
            f"max={max(index_residuals_ns) / 1e6:.4f}"
        )
        print(
            "corrected codec/camera nearest delta ms: "
            f"median={statistics.median(deltas_ms):.4f} max={max(deltas_ms):.4f}"
        )
        if max(deltas_ms) > 20.0:
            errors.append("codec PTS to Camera2 SENSOR_TIMESTAMP delta exceeds 20ms")

    for warning in warnings:
        print(f"WARNING: {warning}")
    for error in errors:
        print(f"ERROR: {error}")
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
