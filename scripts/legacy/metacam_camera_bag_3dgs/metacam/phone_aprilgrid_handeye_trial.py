#!/usr/bin/env python3
"""Trial AprilGrid hand-eye calibration for phone video + LiDAR SLAM odometry."""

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

_PUPIL_KEEPALIVE: list[Any] = []


@dataclass(frozen=True)
class OdomSample:
    time_rel_sec: float
    t_world_slam: np.ndarray
    q_world_slam_xyzw: np.ndarray


@dataclass
class Detection:
    frame_index: int
    video_time_sec: float
    ids: list[int]
    object_points: np.ndarray
    image_points: np.ndarray
    r_cam_board: np.ndarray | None = None
    t_cam_board: np.ndarray | None = None
    reprojection_error_px: float | None = None


def find_default_video(dataset: Path) -> Path:
    videos = sorted((dataset / "video").glob("*.mp4"))
    if not videos:
        raise FileNotFoundError(f"no mp4 found under {dataset / 'video'}")
    return videos[0]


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


def rotmat_to_qwxyz(rot: np.ndarray) -> np.ndarray:
    trace = float(np.trace(rot))
    if trace > 0:
        s = math.sqrt(trace + 1.0) * 2.0
        return np.array([0.25 * s, (rot[2, 1] - rot[1, 2]) / s, (rot[0, 2] - rot[2, 0]) / s, (rot[1, 0] - rot[0, 1]) / s])
    idx = int(np.argmax(np.diag(rot)))
    if idx == 0:
        s = math.sqrt(1.0 + rot[0, 0] - rot[1, 1] - rot[2, 2]) * 2.0
        return np.array([(rot[2, 1] - rot[1, 2]) / s, 0.25 * s, (rot[0, 1] + rot[1, 0]) / s, (rot[0, 2] + rot[2, 0]) / s])
    if idx == 1:
        s = math.sqrt(1.0 + rot[1, 1] - rot[0, 0] - rot[2, 2]) * 2.0
        return np.array([(rot[0, 2] - rot[2, 0]) / s, (rot[0, 1] + rot[1, 0]) / s, 0.25 * s, (rot[1, 2] + rot[2, 1]) / s])
    s = math.sqrt(1.0 + rot[2, 2] - rot[0, 0] - rot[1, 1]) * 2.0
    return np.array([(rot[1, 0] - rot[0, 1]) / s, (rot[0, 2] + rot[2, 0]) / s, (rot[1, 2] + rot[2, 1]) / s, 0.25 * s])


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


def aprilgrid_object_corners(tag_id: int, tag_cols: int, tag_size: float, tag_spacing: float) -> np.ndarray:
    col = tag_id % tag_cols
    row = tag_id // tag_cols
    pitch = tag_size * (1.0 + tag_spacing)
    x0 = col * pitch
    y0 = row * pitch
    s = tag_size
    return np.array([[x0, y0, 0.0], [x0 + s, y0, 0.0], [x0 + s, y0 + s, 0.0], [x0, y0 + s, 0.0]], dtype=np.float32)


def video_info(video: Path) -> dict[str, float | int]:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"failed to open video: {video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return {"fps": fps, "frames": frames, "duration": frames / fps if fps > 0 else 0.0, "width": width, "height": height}


def make_detector(dictionary_name: str) -> cv2.aruco.ArucoDetector:
    if not hasattr(cv2.aruco, dictionary_name):
        raise ValueError(f"OpenCV has no aruco dictionary: {dictionary_name}")
    params = cv2.aruco.DetectorParameters()
    params.aprilTagQuadDecimate = 1.0
    params.aprilTagMinClusterPixels = 5
    dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary_name))
    return cv2.aruco.ArucoDetector(dictionary, params)


def pupil_family_from_dictionary(dictionary_name: str) -> str | None:
    mapping = {
        "DICT_APRILTAG_16h5": "tag16h5",
        "DICT_APRILTAG_25h9": "tag25h9",
        "DICT_APRILTAG_36h10": "tag36h10",
        "DICT_APRILTAG_36h11": "tag36h11",
    }
    return mapping.get(dictionary_name)


def make_pupil_detector(family: str):
    from pupil_apriltags import Detector

    return Detector(families=family, nthreads=4, quad_decimate=1.0, quad_sigma=0.0, refine_edges=1)


def detect_markers_pupil(gray: np.ndarray, detector: Any, max_tag_id: int, min_decision_margin: float) -> tuple[list[np.ndarray], np.ndarray | None]:
    detections = detector.detect(gray, estimate_tag_pose=False)
    if not detections:
        return [], None
    best_by_id: dict[int, Any] = {}
    for det in detections:
        tag_id = int(det.tag_id)
        if tag_id < 0 or tag_id >= max_tag_id:
            continue
        if float(getattr(det, "decision_margin", 0.0)) < min_decision_margin:
            continue
        previous = best_by_id.get(tag_id)
        if previous is None or float(getattr(det, "decision_margin", 0.0)) > float(getattr(previous, "decision_margin", 0.0)):
            best_by_id[tag_id] = det
    if not best_by_id:
        return [], None
    ordered = [best_by_id[tag_id] for tag_id in sorted(best_by_id)]
    corners = [np.asarray(det.corners, dtype=np.float32).reshape(1, 4, 2) for det in ordered]
    ids = np.asarray([[int(det.tag_id)] for det in ordered], dtype=np.int32)
    return corners, ids


def detect_markers_opencv(gray: np.ndarray, detector: cv2.aruco.ArucoDetector) -> tuple[list[np.ndarray], np.ndarray | None]:
    corners, ids, _ = detector.detectMarkers(gray)
    return list(corners), ids


def detect_aprilgrid(args: argparse.Namespace, video: Path, output_dir: Path) -> tuple[list[Detection], dict[str, Any]]:
    info = video_info(video)
    cap = cv2.VideoCapture(str(video))
    detector_backend = args.detector_backend
    pupil_family = pupil_family_from_dictionary(args.aprilgrid_dictionary)
    pupil_available = False
    if detector_backend in {"auto", "pupil"} and pupil_family is not None:
        try:
            import pupil_apriltags  # noqa: F401

            pupil_available = True
        except Exception:
            pupil_available = False
    if detector_backend == "pupil" and not pupil_available:
        raise RuntimeError("detector backend pupil requested but pupil_apriltags is not installed")
    use_pupil = detector_backend == "pupil" or (detector_backend == "auto" and pupil_available)
    pupil_detector = make_pupil_detector(pupil_family or "tag36h11") if use_pupil else None
    if pupil_detector is not None:
        _PUPIL_KEEPALIVE.append(pupil_detector)
    opencv_detector = None if use_pupil else make_detector(args.aprilgrid_dictionary)
    overlay_dir = output_dir / "overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)
    detections: list[Detection] = []
    all_records: list[dict[str, Any]] = []
    sample_period = 1.0 / args.sample_fps
    sample_times = np.arange(0.0, max(float(info["duration"]) - 1e-6, 0.0), sample_period)
    for sample_idx, sample_time in enumerate(sample_times):
        cap.set(cv2.CAP_PROP_POS_MSEC, float(sample_time * 1000.0))
        ok, frame = cap.read()
        if not ok:
            continue
        frame_index = int(round(sample_time * float(info["fps"])))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if use_pupil:
            corners, ids = detect_markers_pupil(gray, pupil_detector, args.tag_cols * args.tag_rows, args.min_decision_margin)
        else:
            corners, ids = detect_markers_opencv(gray, opencv_detector)
        valid_ids: list[int] = []
        object_points: list[np.ndarray] = []
        image_points: list[np.ndarray] = []
        if ids is not None:
            for marker_corners, marker_id_arr in zip(corners, ids):
                marker_id = int(marker_id_arr[0])
                if marker_id < 0 or marker_id >= args.tag_cols * args.tag_rows:
                    continue
                valid_ids.append(marker_id)
                object_points.append(aprilgrid_object_corners(marker_id, args.tag_cols, args.tag_size, args.tag_spacing))
                image_points.append(marker_corners.reshape(4, 2).astype(np.float32))
        record = {
            "sample_index": int(sample_idx),
            "frame_index": frame_index,
            "video_time_sec": float(sample_time),
            "tag_count": len(valid_ids),
            "ids": valid_ids,
        }
        all_records.append(record)
        if len(valid_ids) >= args.min_tags_per_frame:
            det = Detection(
                frame_index=frame_index,
                video_time_sec=float(sample_time),
                ids=valid_ids,
                object_points=np.concatenate(object_points, axis=0).astype(np.float32),
                image_points=np.concatenate(image_points, axis=0).astype(np.float32),
            )
            detections.append(det)
            if len(detections) <= args.max_overlay_images:
                cv2.aruco.drawDetectedMarkers(frame, [np.asarray(points, dtype=np.float32).reshape(1, 4, 2) for points in image_points], np.asarray(valid_ids, dtype=np.int32))
                cv2.imwrite(str(overlay_dir / f"detection_{len(detections):03d}_t{sample_time:07.3f}.jpg"), frame)
    cap.release()
    report = {
        "video": str(video),
        "video_info": info,
        "sample_fps": args.sample_fps,
        "dictionary": args.aprilgrid_dictionary,
        "detector_backend": "pupil" if use_pupil else "opencv",
        "min_tags_per_frame": args.min_tags_per_frame,
        "sampled_frames": len(sample_times),
        "valid_frames": len(detections),
        "max_tags": max((item["tag_count"] for item in all_records), default=0),
        "mean_tags": float(np.mean([item["tag_count"] for item in all_records])) if all_records else 0.0,
        "records": all_records,
    }
    (output_dir / "detections.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return detections, report


def calibrate_phone_camera(detections: list[Detection], image_size: tuple[int, int], output_dir: Path) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    object_points = [det.object_points for det in detections]
    image_points = [det.image_points for det in detections]
    width, height = image_size
    camera_matrix = np.array([[0.8 * width, 0.0, width / 2.0], [0.0, 0.8 * width, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.zeros((5, 1), dtype=np.float64)
    flags = cv2.CALIB_USE_INTRINSIC_GUESS
    rms, camera_matrix, dist, rvecs, tvecs = cv2.calibrateCamera(object_points, image_points, (width, height), camera_matrix, dist, flags=flags)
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


def solve_board_poses(detections: list[Detection], camera_matrix: np.ndarray, dist: np.ndarray) -> dict[str, Any]:
    errors = []
    valid = 0
    for det in detections:
        ok, rvec, tvec = cv2.solvePnP(det.object_points, det.image_points, camera_matrix, dist, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            continue
        projected, _ = cv2.projectPoints(det.object_points, rvec, tvec, camera_matrix, dist)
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
    results: list[dict[str, Any]] = []
    valid_detections = [det for det in detections if det.r_cam_board is not None and det.t_cam_board is not None]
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
                left_errors_rot = []
                left_errors_trans = []
                x = transform_matrix(np.asarray(r_base2world, dtype=np.float64), np.asarray(t_base2world, dtype=np.float64).reshape(3))
                z = transform_matrix(r_phone_slam, t_phone_slam)
                for rwc, twc, rbg, tbg in zip(r_world2cam, t_world2cam, r_base2gripper, t_base2gripper):
                    a = transform_matrix(rwc, twc.reshape(3))
                    b = transform_matrix(rbg, tbg.reshape(3))
                    lhs = a @ x
                    rhs = z @ b
                    left_errors_rot.append(rotation_error_deg(lhs[:3, :3], rhs[:3, :3]))
                    left_errors_trans.append(float(np.linalg.norm(lhs[:3, 3] - rhs[:3, 3])))
                result = {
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
                        "rotation_deg_mean": float(np.mean(left_errors_rot)),
                        "rotation_deg_median": float(np.median(left_errors_rot)),
                        "translation_m_mean": float(np.mean(left_errors_trans)),
                        "translation_m_median": float(np.median(left_errors_trans)),
                        "translation_m_max": float(np.max(left_errors_trans)),
                    },
                }
                results.append(result)
            except Exception as exc:
                results.append({"offset": offset, "method": method_name, "status": "failed", "reason": str(exc), "paired_frames": len(used)})
    ok = [item for item in results if item.get("status") == "ok"]
    if not ok:
        raise RuntimeError("no successful hand-eye calibration result")
    best = sorted(
        ok,
        key=lambda item: (
            int(item.get("paired_frames", 0)),
            -float((item.get("residual") or {}).get("rotation_deg_median", 1e9)),
            -float((item.get("residual") or {}).get("translation_m_median", 1e9)),
        ),
        reverse=True,
    )[0]
    (output_dir / "offset_scan.json").write_text(json.dumps({"center_offset": center_offset, "best": best, "results": results}, indent=2, ensure_ascii=False))
    (output_dir / "best_extrinsic.json").write_text(json.dumps(best, indent=2, ensure_ascii=False))
    return best, results


def write_report(output_dir: Path, detection_report: dict[str, Any], intrinsics_report: dict[str, Any] | None, pnp_report: dict[str, Any] | None, best: dict[str, Any] | None) -> None:
    lines = ["# AprilGrid Hand-Eye Calibration", ""]
    lines.append(f"Sampled frames: `{detection_report.get('sampled_frames')}`")
    lines.append(f"Valid detection frames: `{detection_report.get('valid_frames')}`")
    lines.append(f"Max tags in a frame: `{detection_report.get('max_tags')}`")
    lines.append(f"Mean tags per sampled frame: `{detection_report.get('mean_tags')}`")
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
    parser.add_argument("--sample-fps", type=float, default=float(os.environ.get("APRILGRID_SAMPLE_FPS", "5")))
    parser.add_argument("--tag-cols", type=int, default=int(os.environ.get("APRILGRID_TAG_COLS", "6")))
    parser.add_argument("--tag-rows", type=int, default=int(os.environ.get("APRILGRID_TAG_ROWS", "6")))
    parser.add_argument("--tag-size", type=float, default=float(os.environ.get("APRILGRID_TAG_SIZE", "0.088")))
    parser.add_argument("--tag-spacing", type=float, default=float(os.environ.get("APRILGRID_TAG_SPACING", "0.3")))
    parser.add_argument("--aprilgrid-dictionary", default=os.environ.get("APRILGRID_DICTIONARY", "DICT_APRILTAG_36h11"))
    parser.add_argument("--detector-backend", choices=["auto", "pupil", "opencv"], default=os.environ.get("APRILGRID_DETECTOR", "auto"))
    parser.add_argument("--min-decision-margin", type=float, default=float(os.environ.get("APRILTAG_MIN_DECISION_MARGIN", "5.0")))
    parser.add_argument("--min-tags-per-frame", type=int, default=int(os.environ.get("MIN_TAGS_PER_FRAME", "4")))
    parser.add_argument("--min-calib-frames", type=int, default=int(os.environ.get("MIN_CALIB_FRAMES", "15")))
    parser.add_argument("--phone-time-offset", type=float, default=None)
    parser.add_argument("--offset-radius", type=float, default=float(os.environ.get("PHONE_OFFSET_RADIUS", "0.5")))
    parser.add_argument("--offset-step", type=float, default=float(os.environ.get("PHONE_OFFSET_STEP", "0.02")))
    parser.add_argument("--max-overlay-images", type=int, default=int(os.environ.get("MAX_OVERLAY_IMAGES", "24")))
    parser.add_argument("--skip-hand-eye", action="store_true", default=os.environ.get("SKIP_HAND_EYE", "0") == "1")
    parser.add_argument("--skip-colmap-validation", action="store_true", default=os.environ.get("SKIP_COLMAP_VALIDATION", "0") == "1")
    parser.add_argument("--max-pnp-median-error-px", type=float, default=float(os.environ.get("MAX_PNP_MEDIAN_ERROR_PX", "5.0")))
    parser.add_argument("--max-handeye-rotation-median-deg", type=float, default=float(os.environ.get("MAX_HANDEYE_ROTATION_MEDIAN_DEG", "10.0")))
    parser.add_argument("--force", action="store_true", default=os.environ.get("FORCE", "0") == "1")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.dataset = args.dataset.resolve()
    args.video = (args.video or find_default_video(args.dataset)).resolve()
    args.odom = (args.odom or args.dataset / "odom-realtime.csv").resolve()
    args.output = (args.output or args.dataset / "outputs" / "phone_aprilgrid_handeye").resolve()
    if args.force and args.output.exists():
        shutil.rmtree(args.output)
    args.output.mkdir(parents=True, exist_ok=True)

    print(f"[input] dataset={args.dataset}")
    print(f"[input] video={args.video}")
    print(f"[input] odom={args.odom}")
    print(f"[output] {args.output}")

    detections, detection_report = detect_aprilgrid(args, args.video, args.output)
    intrinsics_report = None
    pnp_report = None
    best = None
    if args.skip_hand_eye:
        write_report(args.output, detection_report, None, None, None)
        return
    if len(detections) < args.min_calib_frames:
        write_report(args.output, detection_report, None, None, None)
        raise SystemExit(
            f"not enough AprilGrid detection frames: {len(detections)} < {args.min_calib_frames}. "
            "Try a different APRILGRID_DICTIONARY or install/use a stronger AprilTag detector."
        )
    info = detection_report["video_info"]
    camera_matrix, dist, intrinsics_report = calibrate_phone_camera(detections, (int(info["width"]), int(info["height"])), args.output)
    pnp_report = solve_board_poses(detections, camera_matrix, dist)
    odom = load_odom(args.odom)
    best, _ = scan_handeye(args, detections, odom, args.output, float(info["duration"]))
    write_report(args.output, detection_report, intrinsics_report, pnp_report, best)
    pnp_median = float(pnp_report.get("median_reprojection_error_px") or 1e9)
    handeye_rot = float((best.get("residual") or {}).get("rotation_deg_median") or 1e9)
    quality_ok = pnp_median <= args.max_pnp_median_error_px and handeye_rot <= args.max_handeye_rotation_median_deg
    if not quality_ok:
        (args.output / "colmap_validation.md").write_text(
            "Skipped COLMAP validation because calibration quality is too low.\n"
            f"PnP median error px: {pnp_median}\n"
            f"Hand-eye median rotation residual deg: {handeye_rot}\n"
        )
    elif not args.skip_colmap_validation:
        run_colmap_validation(args, args.output / "best_extrinsic.json", args.output)


if __name__ == "__main__":
    main()
    os._exit(0)
