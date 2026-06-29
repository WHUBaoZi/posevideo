#!/usr/bin/env python3
"""Trial chessboard hand-eye calibration for phone video + LiDAR SLAM odometry."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class OdomSample:
    time_rel_sec: float
    t_world_slam: np.ndarray
    q_world_slam_xyzw: np.ndarray


@dataclass
class Detection:
    frame_index: int
    video_time_sec: float
    image_points: np.ndarray
    r_cam_board: np.ndarray | None = None
    t_cam_board: np.ndarray | None = None
    reprojection_error_px: float | None = None


def find_default_video(dataset: Path) -> Path:
    videos = sorted((dataset / "video").glob("*.mp4"))
    if not videos:
        raise FileNotFoundError(f"no mp4 found under {dataset / 'video'}")
    return videos[0]


def parse_corners(value: str) -> tuple[int, int]:
    text = value.lower().replace(",", "x")
    parts = [part.strip() for part in text.split("x") if part.strip()]
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("expected WIDTHxHEIGHT, e.g. 7x5")
    return int(parts[0]), int(parts[1])


def load_odom(odom_csv: Path) -> list[OdomSample]:
    rows: list[tuple[float, np.ndarray, np.ndarray]] = []
    with odom_csv.open(newline="") as file:
        reader = csv.reader(file)
        for row in reader:
            if not row or row[0].startswith("#"):
                continue
            if len(row) < 8:
                continue
            timestamp = float(row[0])
            if timestamp > 1e15:
                timestamp /= 1e9
            elif timestamp > 1e12:
                timestamp /= 1e6
            t = np.array([float(row[1]), float(row[2]), float(row[3])], dtype=np.float64)
            q = np.array([float(row[4]), float(row[5]), float(row[6]), float(row[7])], dtype=np.float64)
            q /= np.linalg.norm(q)
            rows.append((timestamp, t, q))
    if len(rows) < 2:
        raise RuntimeError(f"not enough odom samples: {odom_csv}")
    rows.sort(key=lambda item: item[0])
    start = rows[0][0]
    return [OdomSample(timestamp - start, t, q) for timestamp, t, q in rows]


def quat_xyzw_to_rotmat(q: np.ndarray) -> np.ndarray:
    x, y, z, w = q
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def slerp_xyzw(a: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    if dot > 0.9995:
        q = a + alpha * (b - a)
        return q / np.linalg.norm(q)
    theta_0 = math.acos(max(-1.0, min(1.0, dot)))
    theta = theta_0 * alpha
    sin_theta = math.sin(theta)
    sin_theta_0 = math.sin(theta_0)
    return math.cos(theta) * a + sin_theta * (b - dot * a) / sin_theta_0


def interpolate_odom(samples: list[OdomSample], time_rel_sec: float) -> tuple[np.ndarray, np.ndarray]:
    times = [sample.time_rel_sec for sample in samples]
    idx = int(np.searchsorted(times, time_rel_sec))
    if idx <= 0 or idx >= len(samples):
        raise ValueError("outside odom range")
    before = samples[idx - 1]
    after = samples[idx]
    span = after.time_rel_sec - before.time_rel_sec
    alpha = (time_rel_sec - before.time_rel_sec) / span
    t = (1.0 - alpha) * before.t_world_slam + alpha * after.t_world_slam
    q = slerp_xyzw(before.q_world_slam_xyzw, after.q_world_slam_xyzw, float(alpha))
    return t, q


def invert_transform(rot: np.ndarray, trans: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    inv_rot = rot.T
    inv_trans = -inv_rot @ trans.reshape(3)
    return inv_rot, inv_trans


def transform_matrix(rot: np.ndarray, trans: np.ndarray) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3] = trans.reshape(3)
    return mat


def rotation_error_deg(a: np.ndarray, b: np.ndarray) -> float:
    delta = b.T @ a
    cos_angle = float(np.clip((np.trace(delta) - 1.0) / 2.0, -1.0, 1.0))
    return math.degrees(math.acos(cos_angle))


def video_info(video: Path) -> dict[str, float | int]:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"failed to open video: {video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    duration = frames / fps if fps > 0 else 0.0
    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(video),
            ],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if result.returncode == 0 and result.stdout.strip():
            duration = float(result.stdout.strip())
    except Exception:
        pass
    return {"fps": fps, "frames": frames, "duration": duration, "width": width, "height": height}


def chessboard_object_points(corners: tuple[int, int], square_size: float) -> np.ndarray:
    cols, rows = corners
    points = np.zeros((rows * cols, 3), dtype=np.float32)
    grid_x, grid_y = np.meshgrid(np.arange(cols), np.arange(rows))
    points[:, 0] = grid_x.reshape(-1) * square_size
    points[:, 1] = grid_y.reshape(-1) * square_size
    return points


def detect_chessboard(args: argparse.Namespace, video: Path, output_dir: Path) -> tuple[list[Detection], dict[str, Any]]:
    info = video_info(video)
    cap = cv2.VideoCapture(str(video))
    overlay_dir = output_dir / "overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)
    pattern = args.chessboard_corners
    flags = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY | cv2.CALIB_CB_NORMALIZE_IMAGE
    sample_period = 1.0 / args.sample_fps
    sample_times = np.arange(0.0, max(float(info["duration"]) - 1e-6, 0.0), sample_period)
    detections: list[Detection] = []
    records: list[dict[str, Any]] = []
    for sample_idx, sample_time in enumerate(sample_times):
        cap.set(cv2.CAP_PROP_POS_MSEC, float(sample_time * 1000.0))
        ok, frame = cap.read()
        if not ok:
            continue
        frame_index = int(round(sample_time * float(info["fps"])))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCornersSB(gray, pattern, flags)
        if found:
            # SB already returns subpixel corners; this extra refinement is harmless when it converges.
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
            try:
                corners = cv2.cornerSubPix(gray, corners.astype(np.float32), (5, 5), (-1, -1), criteria)
            except cv2.error:
                corners = corners.astype(np.float32)
            image_points = corners.reshape(-1, 2).astype(np.float32)
            detections.append(Detection(frame_index=frame_index, video_time_sec=float(sample_time), image_points=image_points))
            if len(detections) <= args.max_overlay_images:
                overlay = frame.copy()
                cv2.drawChessboardCorners(overlay, pattern, corners, found)
                cv2.imwrite(str(overlay_dir / f"detection_{len(detections):03d}_t{sample_time:07.3f}.jpg"), overlay)
        records.append(
            {
                "sample_index": int(sample_idx),
                "frame_index": frame_index,
                "video_time_sec": float(sample_time),
                "detected": bool(found),
                "corner_count": int(len(corners)) if found else 0,
            }
        )
    cap.release()
    report = {
        "video": str(video),
        "video_info": info,
        "sample_fps": args.sample_fps,
        "chessboard_corners": list(pattern),
        "square_size_m": args.square_size,
        "sampled_frames": len(sample_times),
        "valid_frames": len(detections),
        "records": records,
    }
    (output_dir / "detections.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return detections, report


def calibrate_phone_camera(
    detections: list[Detection],
    object_points: np.ndarray,
    image_size: tuple[int, int],
    output_dir: Path,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    obj = [object_points for _ in detections]
    img = [det.image_points for det in detections]
    width, height = image_size
    camera_matrix = np.array([[0.8 * width, 0.0, width / 2.0], [0.0, 0.8 * width, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.zeros((5, 1), dtype=np.float64)
    flags = cv2.CALIB_USE_INTRINSIC_GUESS
    rms, camera_matrix, dist, _, _ = cv2.calibrateCamera(obj, img, (width, height), camera_matrix, dist, flags=flags)
    dist = dist.reshape(-1)
    report = {
        "rms_reprojection_error_px": float(rms),
        "valid_frames": len(detections),
        "image_size": {"width": width, "height": height},
        "camera_matrix": camera_matrix.tolist(),
        "distortion_opencv": [float(value) for value in dist],
    }
    (output_dir / "phone_intrinsics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return camera_matrix, dist, report


def solve_board_poses(detections: list[Detection], object_points: np.ndarray, camera_matrix: np.ndarray, dist: np.ndarray) -> dict[str, Any]:
    errors = []
    valid = 0
    for det in detections:
        ok, rvec, tvec = cv2.solvePnP(object_points, det.image_points, camera_matrix, dist, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            continue
        projected, _ = cv2.projectPoints(object_points, rvec, tvec, camera_matrix, dist)
        err = np.linalg.norm(projected.reshape(-1, 2) - det.image_points.reshape(-1, 2), axis=1)
        det.r_cam_board, _ = cv2.Rodrigues(rvec)
        det.t_cam_board = tvec.reshape(3)
        det.reprojection_error_px = float(np.mean(err))
        errors.append(det.reprojection_error_px)
        valid += 1
    return {
        "pnp_valid_frames": valid,
        "mean_reprojection_error_px": float(np.mean(errors)) if errors else None,
        "median_reprojection_error_px": float(np.median(errors)) if errors else None,
        "max_reprojection_error_px": float(np.max(errors)) if errors else None,
    }


def scan_handeye(args: argparse.Namespace, detections: list[Detection], odom: list[OdomSample], output_dir: Path, video_duration: float) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    odom_duration = odom[-1].time_rel_sec - odom[0].time_rel_sec
    center_offset = args.phone_time_offset
    if center_offset is None:
        center_offset = odom_duration - video_duration
    start = center_offset - args.offset_radius
    count = int(round((2.0 * args.offset_radius) / args.offset_step)) + 1
    offsets = [round(start + idx * args.offset_step, 10) for idx in range(count)]
    methods = {
        "SHAH": cv2.CALIB_ROBOT_WORLD_HAND_EYE_SHAH,
        "LI": cv2.CALIB_ROBOT_WORLD_HAND_EYE_LI,
    }
    valid_detections = [det for det in detections if det.r_cam_board is not None and det.t_cam_board is not None]
    results: list[dict[str, Any]] = []
    for offset in offsets:
        r_world2cam = []
        t_world2cam = []
        r_base2gripper = []
        t_base2gripper = []
        used = []
        for det in valid_detections:
            slam_time = det.video_time_sec + offset
            try:
                t_world_slam, q_world_slam = interpolate_odom(odom, slam_time)
            except ValueError:
                continue
            r_world_slam = quat_xyzw_to_rotmat(q_world_slam)
            r_slam_world, t_slam_world = invert_transform(r_world_slam, t_world_slam)
            r_world2cam.append(det.r_cam_board)
            t_world2cam.append(det.t_cam_board.reshape(3, 1))
            r_base2gripper.append(r_slam_world)
            t_base2gripper.append(t_slam_world.reshape(3, 1))
            used.append(det)
        if len(used) < 3:
            results.append({"offset": offset, "status": "failed", "reason": "not enough paired poses", "paired_frames": len(used)})
            continue
        for method_name, method in methods.items():
            try:
                r_base2world, t_base2world, r_gripper2cam, t_gripper2cam = cv2.calibrateRobotWorldHandEye(
                    r_world2cam,
                    t_world2cam,
                    r_base2gripper,
                    t_base2gripper,
                    method=method,
                )
                r_phone_slam = np.asarray(r_gripper2cam, dtype=np.float64)
                t_phone_slam = np.asarray(t_gripper2cam, dtype=np.float64).reshape(3)
                r_slam_phone, t_slam_phone = invert_transform(r_phone_slam, t_phone_slam)
                x = transform_matrix(np.asarray(r_base2world, dtype=np.float64), np.asarray(t_base2world, dtype=np.float64).reshape(3))
                z = transform_matrix(r_phone_slam, t_phone_slam)
                rot_errors = []
                trans_errors = []
                for rwc, twc, rbg, tbg in zip(r_world2cam, t_world2cam, r_base2gripper, t_base2gripper):
                    lhs = transform_matrix(rwc, twc.reshape(3)) @ x
                    rhs = z @ transform_matrix(rbg, tbg.reshape(3))
                    rot_errors.append(rotation_error_deg(lhs[:3, :3], rhs[:3, :3]))
                    trans_errors.append(float(np.linalg.norm(lhs[:3, 3] - rhs[:3, 3])))
                results.append(
                    {
                        "status": "ok",
                        "method": method_name,
                        "offset": offset,
                        "paired_frames": len(used),
                        "r_slam_phone": r_slam_phone.tolist(),
                        "t_slam_phone": [float(value) for value in t_slam_phone],
                        "r_phone_slam": r_phone_slam.tolist(),
                        "t_phone_slam": [float(value) for value in t_phone_slam],
                        "r_base2world": np.asarray(r_base2world).tolist(),
                        "t_base2world": [float(value) for value in np.asarray(t_base2world).reshape(3)],
                        "residual": {
                            "rotation_deg_mean": float(np.mean(rot_errors)),
                            "rotation_deg_median": float(np.median(rot_errors)),
                            "translation_m_mean": float(np.mean(trans_errors)),
                            "translation_m_median": float(np.median(trans_errors)),
                            "translation_m_max": float(np.max(trans_errors)),
                        },
                    }
                )
            except Exception as exc:
                results.append({"offset": offset, "method": method_name, "status": "failed", "reason": str(exc), "paired_frames": len(used)})
    ok = [item for item in results if item.get("status") == "ok"]
    if not ok:
        raise RuntimeError("no successful hand-eye calibration result")
    best = sorted(
        ok,
        key=lambda item: (
            int(item.get("paired_frames", 0)),
            -float((item.get("residual") or {}).get("translation_m_median", 1e9)),
            -float((item.get("residual") or {}).get("rotation_deg_median", 1e9)),
        ),
        reverse=True,
    )[0]
    (output_dir / "offset_scan.json").write_text(json.dumps({"center_offset": center_offset, "best": best, "results": results}, indent=2, ensure_ascii=False))
    (output_dir / "best_extrinsic.json").write_text(json.dumps(best, indent=2, ensure_ascii=False))
    return best, results


def write_report(output_dir: Path, detection_report: dict[str, Any], intrinsics_report: dict[str, Any] | None, pnp_report: dict[str, Any] | None, best: dict[str, Any] | None) -> None:
    lines = ["# Chessboard Hand-Eye Calibration", ""]
    lines.append(f"Sampled frames: `{detection_report.get('sampled_frames')}`")
    lines.append(f"Valid detection frames: `{detection_report.get('valid_frames')}`")
    lines.append(f"Chessboard corners: `{detection_report.get('chessboard_corners')}`")
    lines.append(f"Square size m: `{detection_report.get('square_size_m')}`")
    if intrinsics_report:
        lines.append("")
        lines.append(f"Camera calibration frames: `{intrinsics_report.get('valid_frames')}`")
        lines.append(f"Camera RMS reprojection px: `{intrinsics_report.get('rms_reprojection_error_px')}`")
    if pnp_report:
        lines.append(f"PnP valid frames: `{pnp_report.get('pnp_valid_frames')}`")
        lines.append(f"PnP median reprojection px: `{pnp_report.get('median_reprojection_error_px')}`")
    if best:
        residual = best.get("residual") or {}
        lines.append("")
        lines.append(f"Best offset: `{best.get('offset')}`")
        lines.append(f"Best method: `{best.get('method')}`")
        lines.append(f"Paired frames: `{best.get('paired_frames')}`")
        lines.append(f"Median rotation residual deg: `{residual.get('rotation_deg_median')}`")
        lines.append(f"Median translation residual m: `{residual.get('translation_m_median')}`")
    (output_dir / "calibration_report.md").write_text("\n".join(lines) + "\n")


def run_cmd(cmd: list[str], log_path: Path | None = None) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    print("[cmd] " + " ".join(cmd), flush=True)
    result = subprocess.run(cmd, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(result.stdout)
    if result.returncode != 0:
        if result.stdout:
            print(result.stdout[-4000:])
        raise RuntimeError(f"command failed: {' '.join(cmd)}")
    return result


def run_colmap_validation(args: argparse.Namespace, best_path: Path, output_dir: Path) -> None:
    validation_dataset = args.validation_dataset
    if validation_dataset is None:
        candidate = args.dataset.parent / "luotianyi_phone"
        validation_dataset = candidate if candidate.exists() else args.dataset
    validation_dataset = validation_dataset.resolve()
    source_root = validation_dataset / "outputs" / "3dgs" / "phone_colmap_slam_init_4k_2hz_offset_scan"
    if not (source_root / "database.db").exists() or not (source_root / "frame_manifest.json").exists():
        (output_dir / "colmap_validation.md").write_text(f"Skipped COLMAP validation; missing source artifacts under {source_root}\n")
        return
    validation_output = output_dir / "colmap_validation"
    run_cmd(
        [
            "python3",
            "scripts/metacam/phone_slam_colmap_trial.py",
            "--extrinsic-json",
            str(best_path),
            "--output",
            str(source_root),
            "--calibrated-output",
            str(validation_output),
            str(validation_dataset),
        ],
        log_path=output_dir / "logs" / "colmap_validation.log",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--odom", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--validation-dataset", type=Path)
    parser.add_argument("--sample-fps", type=float, default=float(os.environ.get("CHESSBOARD_SAMPLE_FPS", "5")))
    parser.add_argument("--chessboard-corners", type=parse_corners, default=parse_corners(os.environ.get("CHESSBOARD_CORNERS", "7x5")))
    parser.add_argument("--square-size", type=float, default=float(os.environ.get("CHESSBOARD_SQUARE_SIZE", "0.093")))
    parser.add_argument("--min-calib-frames", type=int, default=int(os.environ.get("MIN_CALIB_FRAMES", "15")))
    parser.add_argument("--phone-time-offset", type=float, default=None)
    parser.add_argument("--offset-radius", type=float, default=float(os.environ.get("PHONE_OFFSET_RADIUS", "0.5")))
    parser.add_argument("--offset-step", type=float, default=float(os.environ.get("PHONE_OFFSET_STEP", "0.02")))
    parser.add_argument("--max-overlay-images", type=int, default=int(os.environ.get("MAX_OVERLAY_IMAGES", "24")))
    parser.add_argument("--skip-hand-eye", action="store_true", default=os.environ.get("SKIP_HAND_EYE", "0") == "1")
    parser.add_argument("--skip-colmap-validation", action="store_true", default=os.environ.get("SKIP_COLMAP_VALIDATION", "0") == "1")
    parser.add_argument("--max-pnp-median-error-px", type=float, default=float(os.environ.get("MAX_PNP_MEDIAN_ERROR_PX", "3.0")))
    parser.add_argument("--max-handeye-rotation-median-deg", type=float, default=float(os.environ.get("MAX_HANDEYE_ROTATION_MEDIAN_DEG", "10.0")))
    parser.add_argument("--force", action="store_true", default=os.environ.get("FORCE", "0") == "1")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.dataset = args.dataset.resolve()
    args.video = (args.video or find_default_video(args.dataset)).resolve()
    args.odom = (args.odom or args.dataset / "odom-realtime.csv").resolve()
    args.output = (args.output or args.dataset / "outputs" / "phone_chessboard_handeye").resolve()
    if args.force and args.output.exists():
        shutil.rmtree(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"[input] dataset={args.dataset}")
    print(f"[input] video={args.video}")
    print(f"[input] odom={args.odom}")
    print(f"[output] {args.output}")
    detections, detection_report = detect_chessboard(args, args.video, args.output)
    if args.skip_hand_eye:
        write_report(args.output, detection_report, None, None, None)
        return
    if len(detections) < args.min_calib_frames:
        write_report(args.output, detection_report, None, None, None)
        raise SystemExit(f"not enough chessboard detection frames: {len(detections)} < {args.min_calib_frames}")
    object_points = chessboard_object_points(args.chessboard_corners, args.square_size)
    info = detection_report["video_info"]
    camera_matrix, dist, intrinsics_report = calibrate_phone_camera(detections, object_points, (int(info["width"]), int(info["height"])), args.output)
    pnp_report = solve_board_poses(detections, object_points, camera_matrix, dist)
    pnp_median = float(pnp_report.get("median_reprojection_error_px") or 1e9)
    if pnp_median > args.max_pnp_median_error_px:
        write_report(args.output, detection_report, intrinsics_report, pnp_report, None)
        raise SystemExit(f"PnP reprojection error too high: median={pnp_median:.3f}px > {args.max_pnp_median_error_px:.3f}px")
    odom = load_odom(args.odom)
    best, _ = scan_handeye(args, detections, odom, args.output, float(info["duration"]))
    write_report(args.output, detection_report, intrinsics_report, pnp_report, best)
    handeye_rot = float((best.get("residual") or {}).get("rotation_deg_median") or 1e9)
    if handeye_rot > args.max_handeye_rotation_median_deg:
        (args.output / "colmap_validation.md").write_text(
            "Skipped COLMAP validation because calibration quality is too low.\n"
            f"Hand-eye median rotation residual deg: {handeye_rot}\n"
        )
    elif not args.skip_colmap_validation:
        run_colmap_validation(args, args.output / "best_extrinsic.json", args.output)


if __name__ == "__main__":
    main()
