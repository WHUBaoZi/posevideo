#!/usr/bin/env python3
"""Trial pipeline: phone video frames + SLAM odometry initial poses for COLMAP.

This is intentionally a small experiment driver, not a stable public entrypoint.
It extracts phone video frames once, builds one COLMAP feature/match database,
then scans phone-to-SLAM time offsets by feeding SLAM poses as initial COLMAP
camera poses for point triangulation and bundle adjustment.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import sqlite3
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from prepare_stereo_pinhole_colmap_from_slam import (
    c2w_to_colmap_w2c,
    camera_center_from_w2c,
    qvec_wxyz_to_rotmat,
    rotmat_to_qvec_wxyz,
    rotation_delta_deg,
    slerp_xyzw,
)


@dataclass(frozen=True)
class FrameRecord:
    image_id: int
    name: str
    video_time_sec: float
    frame_index: int
    width: int
    height: int


@dataclass(frozen=True)
class OdomSample:
    time_rel_sec: float
    t_c2w: np.ndarray
    q_c2w_xyzw: np.ndarray


def run_cmd(cmd: list[str], log_path: Path | None = None, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    text = " ".join(cmd)
    print(f"[cmd] {text}", flush=True)
    env = os.environ.copy()
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    result = subprocess.run(cmd, cwd=cwd, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(result.stdout)
    if result.returncode != 0:
        if result.stdout:
            print(result.stdout[-4000:], file=sys.stderr)
        raise RuntimeError(f"command failed ({result.returncode}): {text}")
    return result


def find_default_video(dataset: Path) -> Path:
    video_dir = dataset / "video"
    videos = sorted(video_dir.glob("*.mp4"))
    if not videos:
        raise FileNotFoundError(f"no mp4 found in {video_dir}")
    return videos[0]


def colmap_use_gpu_default() -> str:
    override = os.environ.get("COLMAP_USE_GPU")
    if override is not None:
        return override
    if not os.environ.get("DISPLAY"):
        return "0"
    return "1" if shutil.which("nvidia-smi") and subprocess.run(["nvidia-smi"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0 else "0"


def load_frame_manifest(path: Path) -> list[FrameRecord]:
    data = json.loads(path.read_text())
    return [FrameRecord(**item) for item in data["frames"]]


def write_frame_manifest(path: Path, frames: list[FrameRecord], video: Path, sample_fps: float) -> None:
    payload = {
        "video": str(video),
        "sample_fps": sample_fps,
        "frame_count": len(frames),
        "image_size": {"width": frames[0].width if frames else 0, "height": frames[0].height if frames else 0},
        "frames": [frame.__dict__ for frame in frames],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def extract_frames(video: Path, image_dir: Path, manifest_path: Path, sample_fps: float, force: bool) -> list[FrameRecord]:
    if manifest_path.exists() and image_dir.exists() and not force:
        frames = load_frame_manifest(manifest_path)
        if frames:
            print(f"[frames] reuse {len(frames)} frames from {image_dir}")
            return frames

    import cv2

    if image_dir.exists():
        shutil.rmtree(image_dir)
    image_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"failed to open video: {video}")
    native_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    period = 1.0 / sample_fps
    duration = frame_count / native_fps if native_fps > 0 and frame_count > 0 else 0.0
    target_times = np.arange(0.0, max(duration - 1e-6, 0.0), period)
    print(f"[frames] extracting {len(target_times)} frames at {sample_fps:g}fps from {width}x{height} video")

    frames: list[FrameRecord] = []
    for image_id, target_time in enumerate(target_times, start=1):
        cap.set(cv2.CAP_PROP_POS_MSEC, float(target_time * 1000.0))
        ok, frame = cap.read()
        if not ok:
            continue
        actual_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
        actual_time = float(actual_msec / 1000.0) if actual_msec > 0 else float(target_time)
        frame_index = int(round(actual_time * native_fps))
        name = f"{image_id:06d}_t{target_time:09.3f}.jpg"
        cv2.imwrite(str(image_dir / name), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        frames.append(FrameRecord(image_id=image_id, name=name, video_time_sec=float(target_time), frame_index=frame_index, width=width, height=height))
        if image_id % 50 == 0:
            print(f"[frames] wrote {image_id}/{len(target_times)}", flush=True)
    cap.release()
    write_frame_manifest(manifest_path, frames, video, sample_fps)
    print(f"[frames] wrote {len(frames)} frames to {image_dir}")
    return frames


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
    t0 = rows[0][0]
    return [OdomSample(time_rel_sec=ts - t0, t_c2w=t, q_c2w_xyzw=q) for ts, t, q in rows]


def interpolate_odom(samples: list[OdomSample], time_rel_sec: float) -> tuple[np.ndarray, np.ndarray]:
    times = [sample.time_rel_sec for sample in samples]
    idx = int(np.searchsorted(times, time_rel_sec))
    if idx <= 0 or idx >= len(samples):
        raise ValueError("outside odom range")
    before = samples[idx - 1]
    after = samples[idx]
    span = after.time_rel_sec - before.time_rel_sec
    if span <= 0:
        raise ValueError("non-monotonic odom")
    alpha = (time_rel_sec - before.time_rel_sec) / span
    t = (1.0 - alpha) * before.t_c2w + alpha * after.t_c2w
    q = slerp_xyzw(before.q_c2w_xyzw, after.q_c2w_xyzw, float(alpha))
    return t, q


def read_database_image_ids(database_path: Path) -> dict[str, int]:
    with sqlite3.connect(database_path) as db:
        rows = db.execute("select image_id, name from images").fetchall()
    return {str(name): int(image_id) for image_id, name in rows}


def sync_database_opencv_camera(database_path: Path, width: int, height: int, camera_params: list[float]) -> None:
    params_blob = np.asarray(camera_params, dtype=np.float64).tobytes()
    with sqlite3.connect(database_path) as db:
        camera_rows = db.execute("select camera_id from cameras order by camera_id").fetchall()
        if camera_rows:
            camera_id = int(camera_rows[0][0])
            db.execute(
                "update cameras set model = ?, width = ?, height = ?, params = ?, prior_focal_length = ? where camera_id = ?",
                (4, width, height, params_blob, 1, camera_id),
            )
        else:
            camera_id = 1
            db.execute(
                "insert into cameras(camera_id, model, width, height, params, prior_focal_length) values (?, ?, ?, ?, ?, ?)",
                (camera_id, 4, width, height, params_blob, 1),
            )
        db.execute("update images set camera_id = ?", (camera_id,))
        db.commit()


def phone_camera_params(args: argparse.Namespace, width: int, height: int) -> list[float]:
    intrinsics_json = getattr(args, "phone_intrinsics_json", None)
    if intrinsics_json:
        data = json.loads(Path(intrinsics_json).read_text())
        k = data["camera_matrix"]
        dist = list(data.get("distortion_opencv", []))
        while len(dist) < 4:
            dist.append(0.0)
        return [
            float(k[0][0]),
            float(k[1][1]),
            float(k[0][2]),
            float(k[1][2]),
            float(dist[0]),
            float(dist[1]),
            float(dist[2]),
            float(dist[3]),
        ]
    focal = float(args.phone_focal if args.phone_focal > 0 else 0.8 * width)
    return [focal, focal, width / 2.0, height / 2.0, 0.0, 0.0, 0.0, 0.0]


def write_pairs(frames: list[FrameRecord], pair_path: Path, temporal_neighbors: int) -> None:
    with pair_path.open("w") as file:
        for i, left in enumerate(frames):
            for j in range(i + 1, min(len(frames), i + 1 + temporal_neighbors)):
                file.write(f"{left.name} {frames[j].name}\n")


def get_image_dir(args: argparse.Namespace) -> Path:
    return Path(getattr(args, "image_dir", args.output / "images"))


def ensure_database(args: argparse.Namespace, frames: list[FrameRecord], width: int, height: int) -> Path:
    database_path = args.output / "database.db"
    pair_path = args.output / "pairs.txt"
    if database_path.exists() and pair_path.exists() and not args.force_features:
        print(f"[colmap] reuse feature database {database_path}")
        return database_path
    if database_path.exists():
        database_path.unlink()
    if args.force_features:
        for sidecar in args.output.glob("database.db-*"):
            sidecar.unlink()

    params = phone_camera_params(args, width, height)
    run_cmd(
        [
            "colmap",
            "feature_extractor",
            "--database_path",
            str(database_path),
            "--image_path",
            str(get_image_dir(args)),
            "--ImageReader.single_camera",
            "1",
            "--ImageReader.camera_model",
            "OPENCV",
            "--ImageReader.camera_params",
            ",".join(f"{value:.12g}" for value in params),
            "--SiftExtraction.use_gpu",
            args.use_gpu,
            "--SiftExtraction.max_image_size",
            str(args.sift_max_image_size),
            "--SiftExtraction.max_num_features",
            str(args.sift_max_num_features),
        ],
        log_path=args.output / "logs" / "feature_extractor.log",
    )
    sync_database_opencv_camera(database_path, width, height, params)
    write_pairs(frames, pair_path, args.temporal_neighbors)
    run_cmd(
        [
            "colmap",
            "matches_importer",
            "--database_path",
            str(database_path),
            "--match_list_path",
            str(pair_path),
            "--match_type",
            "pairs",
            "--SiftMatching.use_gpu",
            args.use_gpu,
        ],
        log_path=args.output / "logs" / "matches_importer.log",
    )
    return database_path


def opencv_camera_params(width: int, height: int, params: list[float]) -> str:
    param_text = " ".join(f"{value:.17g}" for value in params)
    return f"1 OPENCV {width} {height} {param_text}\n"


def euler_to_rotmat(roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
    roll, pitch, yaw = [math.radians(value) for value in (roll_deg, pitch_deg, yaw_deg)]
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    return rz @ ry @ rx


def base_rotation(name: str) -> np.ndarray:
    if name == "identity":
        return np.eye(3, dtype=np.float64)
    if name == "flu_to_optical":
        # Body FLU: x forward, y left, z up. Camera optical: x right, y down, z forward.
        return np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    raise ValueError(f"unknown phone base rotation: {name}")


def apply_slam_to_phone_extrinsic(
    t_slam_c2w: np.ndarray,
    q_slam_c2w_xyzw: np.ndarray,
    phone_t_in_slam: np.ndarray,
    phone_r_in_slam: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    # Baseline is identity. Non-zero values mean T_world_phone = T_world_slam * T_slam_phone.
    r_slam_c2w = qvec_wxyz_to_rotmat(np.array([q_slam_c2w_xyzw[3], q_slam_c2w_xyzw[0], q_slam_c2w_xyzw[1], q_slam_c2w_xyzw[2]], dtype=np.float64))
    r_phone_c2w = r_slam_c2w @ phone_r_in_slam
    t_phone_c2w = t_slam_c2w + r_slam_c2w @ phone_t_in_slam
    q_phone_wxyz = rotmat_to_qvec_wxyz(r_phone_c2w)
    q_phone_xyzw = np.array([q_phone_wxyz[1], q_phone_wxyz[2], q_phone_wxyz[3], q_phone_wxyz[0]], dtype=np.float64)
    return t_phone_c2w, q_phone_xyzw


def write_sparse_init(
    out_dir: Path,
    frames: list[FrameRecord],
    database_image_ids: dict[str, int],
    odom: list[OdomSample],
    offset: float,
    camera_params: list[float],
    phone_t: np.ndarray,
    phone_r: np.ndarray,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    valid: list[tuple[FrameRecord, float, np.ndarray, np.ndarray]] = []
    rejected: list[dict[str, Any]] = []
    for frame in frames:
        slam_time = frame.video_time_sec + offset
        try:
            t_slam, q_slam = interpolate_odom(odom, slam_time)
            t_phone, q_phone = apply_slam_to_phone_extrinsic(t_slam, q_slam, phone_t, phone_r)
            q_wxyz, tvec = c2w_to_colmap_w2c(t_phone, q_phone)
            valid.append((frame, slam_time, q_wxyz, tvec))
        except ValueError as exc:
            rejected.append({"name": frame.name, "video_time_sec": frame.video_time_sec, "slam_time_sec": slam_time, "reason": str(exc)})

    if len(valid) < 3:
        raise RuntimeError(f"offset {offset:.3f} has too few valid frames: {len(valid)}")

    width, height = valid[0][0].width, valid[0][0].height
    (out_dir / "cameras.txt").write_text(opencv_camera_params(width, height, camera_params))
    with (out_dir / "images.txt").open("w") as file:
        file.write("# Image list with two lines of data per image:\n")
        file.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        file.write("#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
        file.write(f"# Number of images: {len(valid)}, mean observations per image: 0\n")
        for frame, _, qvec, tvec in valid:
            image_id = database_image_ids[frame.name]
            q_text = " ".join(f"{value:.17g}" for value in qvec)
            t_text = " ".join(f"{value:.17g}" for value in tvec)
            file.write(f"{image_id} {q_text} {t_text} 1 {frame.name}\n\n")
    (out_dir / "points3D.txt").write_text(
        "# 3D point list with one line of data per point:\n"
        "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n"
        "# Number of points: 0, mean track length: 0\n"
    )
    return {"valid_frames": len(valid), "rejected_frames": len(rejected), "rejected": rejected[:20]}


def parse_model_analyzer(text: str) -> dict[str, Any]:
    stats: dict[str, Any] = {"raw": text}
    patterns = {
        "registered_images": r"Registered images:\s+([0-9]+)",
        "points": r"Points:\s+([0-9]+)",
        "observations": r"Observations:\s+([0-9]+)",
        "mean_track_length": r"Mean track length:\s+([0-9.]+)",
        "mean_observations_per_image": r"Mean observations per image:\s+([0-9.]+)",
        "mean_reprojection_error_px": r"Mean reprojection error:\s+([0-9.]+)px",
    }
    for key, pattern in patterns.items():
        match = re.search(pattern, text)
        if match:
            value = float(match.group(1))
            stats[key] = int(value) if value.is_integer() else value
    return stats


def read_colmap_images_text(path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    images: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    lines = path.read_text().splitlines()
    idx = 0
    while idx < len(lines):
        line = lines[idx].strip()
        idx += 1
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 10:
            qvec = np.array([float(value) for value in parts[1:5]], dtype=np.float64)
            tvec = np.array([float(value) for value in parts[5:8]], dtype=np.float64)
            images[parts[9]] = (qvec, tvec)
        idx += 1
    return images


def qxyzw_to_rotmat(q_xyzw: np.ndarray) -> np.ndarray:
    return qvec_wxyz_to_rotmat(np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=np.float64))


def colmap_w2c_to_c2w(qvec: np.ndarray, tvec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r_w2c = qvec_wxyz_to_rotmat(qvec)
    r_c2w = r_w2c.T
    center = -r_c2w @ tvec
    return r_c2w, center


def rotmat_delta_deg(rot_a: np.ndarray, rot_b: np.ndarray) -> float:
    delta = rot_b.T @ rot_a
    cos_angle = float(np.clip((np.trace(delta) - 1.0) / 2.0, -1.0, 1.0))
    return math.degrees(math.acos(cos_angle))


def average_rotations(rotations: list[np.ndarray]) -> np.ndarray:
    if not rotations:
        return np.eye(3, dtype=np.float64)
    mat = np.zeros((3, 3), dtype=np.float64)
    for rot in rotations:
        mat += rot
    u, _, vt = np.linalg.svd(mat)
    avg = u @ vt
    if np.linalg.det(avg) < 0:
        u[:, -1] *= -1.0
        avg = u @ vt
    return avg


def matrix_to_list(mat: np.ndarray) -> list[list[float]]:
    return [[float(value) for value in row] for row in mat]


def write_pose_delta(init_model: Path, refined_text_model: Path, output: Path) -> dict[str, Any]:
    init_images = read_colmap_images_text(init_model / "images.txt")
    refined_images = read_colmap_images_text(refined_text_model / "images.txt")
    common = sorted(set(init_images) & set(refined_images))
    trans_deltas = []
    rot_deltas = []
    for name in common:
        init_q, init_t = init_images[name]
        refined_q, refined_t = refined_images[name]
        trans_deltas.append(float(np.linalg.norm(camera_center_from_w2c(init_q, init_t) - camera_center_from_w2c(refined_q, refined_t))))
        rot_deltas.append(rotation_delta_deg(init_q, refined_q))
    report = {
        "common_images": len(common),
        "init_images": len(init_images),
        "refined_images": len(refined_images),
        "translation_delta_m": {
            "max": float(np.max(trans_deltas)) if trans_deltas else None,
            "mean": float(np.mean(trans_deltas)) if trans_deltas else None,
            "median": float(np.median(trans_deltas)) if trans_deltas else None,
        },
        "rotation_delta_deg": {
            "max": float(np.max(rot_deltas)) if rot_deltas else None,
            "mean": float(np.mean(rot_deltas)) if rot_deltas else None,
            "median": float(np.median(rot_deltas)) if rot_deltas else None,
        },
    }
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def run_offset(args: argparse.Namespace, frames: list[FrameRecord], database: Path, odom: list[OdomSample], offset: float) -> dict[str, Any]:
    label = f"offset_{offset:+.1f}".replace("+", "")
    suffix_parts = []
    if getattr(args, "phone_label", ""):
        suffix_parts.append(args.phone_label)
    if args.phone_base_rotation != "identity":
        suffix_parts.append(args.phone_base_rotation)
    if any(abs(value) > 1e-9 for value in (args.phone_tx, args.phone_ty, args.phone_tz, args.phone_roll, args.phone_pitch, args.phone_yaw)):
        suffix_parts.append(
            f"tx{args.phone_tx:g}_ty{args.phone_ty:g}_tz{args.phone_tz:g}_r{args.phone_roll:g}_p{args.phone_pitch:g}_y{args.phone_yaw:g}"
        )
    if suffix_parts:
        label = f"{label}_{'_'.join(suffix_parts)}"
    run_dir = args.output / label
    if run_dir.exists() and args.force_offsets:
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    sparse_init = run_dir / "sparse_init"
    sparse_tri = run_dir / "sparse_triangulated"
    sparse_ba = run_dir / "sparse_ba"
    sparse_text = run_dir / "sparse_ba_text"
    logs = run_dir / "logs"
    sparse_tri.mkdir(parents=True, exist_ok=True)
    sparse_ba.mkdir(parents=True, exist_ok=True)
    sparse_text.mkdir(parents=True, exist_ok=True)

    camera_params = phone_camera_params(args, frames[0].width, frames[0].height)
    phone_t = np.array(getattr(args, "phone_translation_vec", [args.phone_tx, args.phone_ty, args.phone_tz]), dtype=np.float64)
    phone_r = np.array(
        getattr(args, "phone_rotation_matrix", base_rotation(args.phone_base_rotation) @ euler_to_rotmat(args.phone_roll, args.phone_pitch, args.phone_yaw)),
        dtype=np.float64,
    )
    database_image_ids = read_database_image_ids(database)
    missing = sorted({frame.name for frame in frames} - set(database_image_ids))
    if missing:
        raise RuntimeError(f"database missing {len(missing)} frames; first missing: {missing[:3]}")

    init_report = write_sparse_init(sparse_init, frames, database_image_ids, odom, offset, camera_params, phone_t, phone_r)
    try:
        run_cmd(
            [
                "colmap",
                "point_triangulator",
                "--database_path",
                str(database),
                "--image_path",
                str(get_image_dir(args)),
                "--input_path",
                str(sparse_init),
                "--output_path",
                str(sparse_tri),
                "--Mapper.ba_refine_focal_length",
                "1",
                "--Mapper.ba_refine_principal_point",
                "1",
                "--Mapper.ba_refine_extra_params",
                "1",
            ],
            log_path=logs / "point_triangulator.log",
        )
        run_cmd(
            [
                "colmap",
                "bundle_adjuster",
                "--input_path",
                str(sparse_tri),
                "--output_path",
                str(sparse_ba),
                "--BundleAdjustment.max_num_iterations",
                str(args.ba_iterations),
                "--BundleAdjustment.refine_focal_length",
                "1",
                "--BundleAdjustment.refine_principal_point",
                "1",
                "--BundleAdjustment.refine_extra_params",
                "1",
            ],
            log_path=logs / "bundle_adjuster.log",
        )
        run_cmd(
            ["colmap", "model_converter", "--input_path", str(sparse_ba), "--output_path", str(sparse_text), "--output_type", "TXT"],
            log_path=logs / "model_converter.log",
        )
        analyzer = run_cmd(["colmap", "model_analyzer", "--path", str(sparse_ba)], log_path=logs / "model_analyzer.log")
        stats = parse_model_analyzer(analyzer.stdout)
        pose_delta = write_pose_delta(sparse_init, sparse_text, run_dir / "pose_delta_after_ba.json")
        result: dict[str, Any] = {
            "offset": offset,
            "label": label,
            "status": "ok",
            "path": str(run_dir),
            "sparse_path": str(sparse_ba),
            "sparse_text_path": str(sparse_text),
            "init": init_report,
            "stats": stats,
            "pose_delta": pose_delta,
        }
    except Exception as exc:
        result = {
            "offset": offset,
            "label": label,
            "status": "failed",
            "path": str(run_dir),
            "error": str(exc),
            "init": init_report,
        }
        (run_dir / "error.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    (run_dir / "colmap_model_stats.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    return result


def choose_best(results: list[dict[str, Any]]) -> dict[str, Any] | None:
    ok = [item for item in results if item.get("status") == "ok"]
    if not ok:
        return None

    def key(item: dict[str, Any]) -> tuple[float, float, float, float]:
        stats = item.get("stats", {})
        pose = item.get("pose_delta", {})
        return (
            float(stats.get("registered_images", 0)),
            float(stats.get("points", 0)),
            -float(stats.get("mean_reprojection_error_px", 1e9)),
            -float((pose.get("translation_delta_m") or {}).get("mean") or 1e9),
        )

    return sorted(ok, key=key, reverse=True)[0]


def make_best_dataset(args: argparse.Namespace, best: dict[str, Any], frames: list[FrameRecord]) -> None:
    best_dir = args.output / "best"
    if best_dir.exists() or best_dir.is_symlink():
        if best_dir.is_symlink() or best_dir.is_file():
            best_dir.unlink()
        else:
            shutil.rmtree(best_dir)
    best_dir.mkdir(parents=True, exist_ok=True)
    image_link = best_dir / "images"
    image_link.symlink_to(args.output / "images", target_is_directory=True)
    sparse_out = best_dir / "sparse" / "0"
    sparse_out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(Path(best["sparse_path"]), sparse_out, dirs_exist_ok=True)
    shutil.copy2(args.output / "database.db", best_dir / "database.db")
    manifest = {
        "kind": "phone_colmap_slam_init_trial",
        "best_offset": best["offset"],
        "source_summary": {
            "frames": len(frames),
            "width": frames[0].width if frames else 0,
            "height": frames[0].height if frames else 0,
            "sample_fps": args.sample_fps,
        },
        "colmap_dataset": str(best_dir),
        "images": [frame.__dict__ for frame in frames],
        "best_result": best,
    }
    (best_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))


def write_summary(output: Path, results: list[dict[str, Any]], best: dict[str, Any] | None) -> None:
    summary = {"best": best, "results": results}
    (output / "phone_sync_scan_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    lines = ["# Phone SLAM Offset Scan", ""]
    if best is None:
        lines.append("No successful offset.")
    else:
        lines.append(f"Best offset: `{best['offset']:.3f}s` (`{best['label']}`)")
    lines.extend(["", "| offset | status | registered | points | reproj px | mean trans delta m | mean rot delta deg |", "|---:|---|---:|---:|---:|---:|---:|"])
    for item in sorted(results, key=lambda value: value["offset"]):
        stats = item.get("stats", {})
        pose = item.get("pose_delta", {})
        trans = (pose.get("translation_delta_m") or {}).get("mean")
        rot = (pose.get("rotation_delta_deg") or {}).get("mean")
        lines.append(
            f"| {item['offset']:.3f} | {item['status']} | {stats.get('registered_images', '')} | "
            f"{stats.get('points', '')} | {stats.get('mean_reprojection_error_px', '')} | "
            f"{'' if trans is None else f'{trans:.4f}'} | {'' if rot is None else f'{rot:.4f}'} |"
        )
    (output / "phone_sync_scan_summary.md").write_text("\n".join(lines) + "\n")


def run_visual_mapper(args: argparse.Namespace, source_output: Path, calib_output: Path) -> tuple[Path, Path, dict[str, Any]]:
    visual_root = calib_output / "visual_mapper"
    model_root = visual_root / "models"
    logs = visual_root / "logs"
    best_text = visual_root / "best_text"
    if args.force_calib and visual_root.exists():
        shutil.rmtree(visual_root)
    model_root.mkdir(parents=True, exist_ok=True)
    if not any(model_root.iterdir()):
        run_cmd(
            [
                "colmap",
                "mapper",
                "--database_path",
                str(source_output / "database.db"),
                "--image_path",
                str(source_output / "images"),
                "--output_path",
                str(model_root),
                "--Mapper.ba_refine_focal_length",
                "1",
                "--Mapper.ba_refine_principal_point",
                "1",
                "--Mapper.ba_refine_extra_params",
                "1",
                "--Mapper.multiple_models",
                "1",
                "--Mapper.max_num_models",
                "5",
                "--Mapper.min_model_size",
                "10",
            ],
            log_path=logs / "mapper.log",
        )

    candidates: list[dict[str, Any]] = []
    for model_dir in sorted(path for path in model_root.iterdir() if path.is_dir()):
        try:
            analyzer = run_cmd(["colmap", "model_analyzer", "--path", str(model_dir)], log_path=logs / f"model_{model_dir.name}_analyzer.log")
            stats = parse_model_analyzer(analyzer.stdout)
            candidates.append({"path": str(model_dir), "stats": stats})
        except Exception as exc:
            candidates.append({"path": str(model_dir), "status": "failed", "error": str(exc)})
    ok = [item for item in candidates if "stats" in item]
    if not ok:
        raise RuntimeError("visual mapper did not produce an analyzable model")
    best = sorted(ok, key=lambda item: (item["stats"].get("registered_images", 0), item["stats"].get("points", 0)), reverse=True)[0]
    best_model = Path(best["path"])
    if best_text.exists():
        shutil.rmtree(best_text)
    best_text.mkdir(parents=True, exist_ok=True)
    run_cmd(
        ["colmap", "model_converter", "--input_path", str(best_model), "--output_path", str(best_text), "--output_type", "TXT"],
        log_path=logs / "best_model_converter.log",
    )
    report = {"best_model": str(best_model), "best_text": str(best_text), "candidates": candidates}
    (visual_root / "visual_mapper_summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    return best_model, best_text, best


def paired_visual_slam_poses(
    visual_images: dict[str, tuple[np.ndarray, np.ndarray]],
    frames: list[FrameRecord],
    odom: list[OdomSample],
    offset: float,
) -> list[dict[str, Any]]:
    frame_by_name = {frame.name: frame for frame in frames}
    pairs: list[dict[str, Any]] = []
    for name in sorted(visual_images):
        frame = frame_by_name.get(name)
        if frame is None:
            continue
        slam_time = frame.video_time_sec + offset
        try:
            t_slam, q_slam = interpolate_odom(odom, slam_time)
        except ValueError:
            continue
        q_visual, t_visual = visual_images[name]
        r_visual, c_visual = colmap_w2c_to_c2w(q_visual, t_visual)
        pairs.append(
            {
                "name": name,
                "video_time_sec": frame.video_time_sec,
                "slam_time_sec": slam_time,
                "r_visual": r_visual,
                "c_visual": c_visual,
                "r_slam": qxyzw_to_rotmat(q_slam),
                "c_slam": t_slam,
            }
        )
    return pairs


def relative_motion_pairs(pairs: list[dict[str, Any]], min_rot_deg: float = 1.0, max_pairs: int = 500) -> tuple[list[np.ndarray], list[np.ndarray]]:
    rel_slam: list[np.ndarray] = []
    rel_visual: list[np.ndarray] = []
    n = len(pairs)
    for stride in (1, 2, 4, 8):
        for idx in range(0, n - stride):
            a = pairs[idx]
            b = pairs[idx + stride]
            r_s = a["r_slam"].T @ b["r_slam"]
            r_v = a["r_visual"].T @ b["r_visual"]
            if max(rotmat_delta_deg(r_s, np.eye(3)), rotmat_delta_deg(r_v, np.eye(3))) < min_rot_deg:
                continue
            rel_slam.append(r_s)
            rel_visual.append(r_v)
            if len(rel_slam) >= max_pairs:
                return rel_slam, rel_visual
    return rel_slam, rel_visual


def estimate_phone_rotation(rel_slam: list[np.ndarray], rel_visual: list[np.ndarray]) -> tuple[np.ndarray, float]:
    import cv2

    zeros = [np.zeros((3, 1), dtype=np.float64) for _ in rel_slam]
    candidates: list[np.ndarray] = []
    methods = [
        cv2.CALIB_HAND_EYE_TSAI,
        cv2.CALIB_HAND_EYE_PARK,
        cv2.CALIB_HAND_EYE_HORAUD,
        cv2.CALIB_HAND_EYE_DANIILIDIS,
    ]
    for method in methods:
        for swapped in (False, True):
            try:
                a = rel_visual if swapped else rel_slam
                b = rel_slam if swapped else rel_visual
                rot, _ = cv2.calibrateHandEye(a, zeros, b, zeros, method=method)
                rot = np.asarray(rot, dtype=np.float64)
                candidates.extend([rot, rot.T])
            except Exception:
                continue
    candidates.extend([np.eye(3, dtype=np.float64), base_rotation("flu_to_optical")])
    best_rot = candidates[0]
    best_error = float("inf")
    for candidate in candidates:
        errors = [rotmat_delta_deg(rv, candidate.T @ rs @ candidate) for rs, rv in zip(rel_slam, rel_visual)]
        error = float(np.median(errors)) if errors else float("inf")
        if error < best_error:
            best_error = error
            best_rot = candidate
    return best_rot, best_error


def estimate_similarity_and_translation(pairs: list[dict[str, Any]], r_slam_phone: np.ndarray) -> dict[str, Any]:
    r_globals = [item["r_visual"] @ (item["r_slam"] @ r_slam_phone).T for item in pairs]
    r_global = average_rotations(r_globals)
    rows = []
    values = []
    for item in pairs:
        a = r_global @ item["c_slam"]
        b = r_global @ item["r_slam"]
        for axis in range(3):
            row = np.zeros(7, dtype=np.float64)
            row[0] = a[axis]
            row[1:4] = b[axis, :]
            row[4 + axis] = 1.0
            rows.append(row)
            values.append(float(item["c_visual"][axis]))
    solution, *_ = np.linalg.lstsq(np.vstack(rows), np.asarray(values, dtype=np.float64), rcond=None)
    scale = float(solution[0])
    scaled_t = solution[1:4]
    t_global = solution[4:7]
    if abs(scale) > 1e-9:
        t_slam_phone = scaled_t / scale
    else:
        t_slam_phone = np.zeros(3, dtype=np.float64)
    center_errors = []
    rotation_errors = []
    for item in pairs:
        pred_center = scale * (r_global @ (item["c_slam"] + item["r_slam"] @ t_slam_phone)) + t_global
        pred_rot = r_global @ item["r_slam"] @ r_slam_phone
        center_errors.append(float(np.linalg.norm(pred_center - item["c_visual"])))
        rotation_errors.append(rotmat_delta_deg(pred_rot, item["r_visual"]))
    return {
        "scale": scale,
        "r_global": r_global,
        "t_global": t_global,
        "t_slam_phone": t_slam_phone,
        "center_error": {
            "mean": float(np.mean(center_errors)) if center_errors else None,
            "median": float(np.median(center_errors)) if center_errors else None,
            "max": float(np.max(center_errors)) if center_errors else None,
        },
        "rotation_error_deg": {
            "mean": float(np.mean(rotation_errors)) if rotation_errors else None,
            "median": float(np.median(rotation_errors)) if rotation_errors else None,
            "max": float(np.max(rotation_errors)) if rotation_errors else None,
        },
    }


def estimate_extrinsics_for_offsets(
    visual_text_model: Path,
    frames: list[FrameRecord],
    odom: list[OdomSample],
    offset_start: float,
    offset_end: float,
    offset_step: float,
    output_dir: Path,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    visual_images = read_colmap_images_text(visual_text_model / "images.txt")
    count = int(round((offset_end - offset_start) / offset_step)) + 1
    offsets = [round(offset_start + i * offset_step, 10) for i in range(count)]
    results: list[dict[str, Any]] = []
    for offset in offsets:
        pairs = paired_visual_slam_poses(visual_images, frames, odom, offset)
        result: dict[str, Any] = {"offset": offset, "paired_images": len(pairs)}
        if len(pairs) < 30:
            result.update({"status": "failed", "reason": "not enough paired visual/slam poses"})
            results.append(result)
            continue
        rel_slam, rel_visual = relative_motion_pairs(pairs)
        result["relative_pairs"] = len(rel_slam)
        if len(rel_slam) < 10:
            result.update({"status": "failed", "reason": "not enough relative motion pairs"})
            results.append(result)
            continue
        r_slam_phone, hand_eye_error = estimate_phone_rotation(rel_slam, rel_visual)
        fit = estimate_similarity_and_translation(pairs, r_slam_phone)
        result.update(
            {
                "status": "ok",
                "hand_eye_median_error_deg": hand_eye_error,
                "scale": fit["scale"],
                "center_error": fit["center_error"],
                "rotation_error_deg": fit["rotation_error_deg"],
                "r_slam_phone": matrix_to_list(r_slam_phone),
                "t_slam_phone": [float(value) for value in fit["t_slam_phone"]],
                "r_global": matrix_to_list(fit["r_global"]),
                "t_global": [float(value) for value in fit["t_global"]],
            }
        )
        results.append(result)
    ok = [item for item in results if item.get("status") == "ok" and item.get("scale", 0.0) > 0.0 and item.get("paired_images", 0) >= 30]
    if not ok:
        raise RuntimeError("no valid extrinsic estimate from visual/slam pose alignment")

    def key(item: dict[str, Any]) -> tuple[float, float, float, float]:
        return (
            -float((item.get("rotation_error_deg") or {}).get("median") or 1e9),
            -float((item.get("center_error") or {}).get("median") or 1e9),
            -float(item.get("hand_eye_median_error_deg") or 1e9),
            float(item.get("paired_images") or 0),
        )

    best = sorted(ok, key=key, reverse=True)[0]
    (output_dir / "extrinsic_scan.json").write_text(json.dumps({"best": best, "results": results}, indent=2, ensure_ascii=False))
    (output_dir / "best_extrinsic.json").write_text(json.dumps(best, indent=2, ensure_ascii=False))
    return best, results


def write_visual_extrinsic_summary(
    calib_output: Path,
    visual_best: dict[str, Any],
    extrinsic_best: dict[str, Any],
    calibrated_result: dict[str, Any],
    calibrated_results: list[dict[str, Any]],
) -> None:
    summary = {
        "visual_mapper": visual_best,
        "best_extrinsic": extrinsic_best,
        "slam_init_calibrated": calibrated_result,
        "all_calibrated_results": calibrated_results,
    }
    (calib_output / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    stats = calibrated_result.get("stats", {})
    lines = [
        "# Phone Visual Extrinsic Calibration",
        "",
        f"Visual mapper registered images: `{visual_best.get('stats', {}).get('registered_images', '')}`",
        f"Best offset: `{extrinsic_best.get('offset')}`",
        f"Paired images: `{extrinsic_best.get('paired_images')}`",
        f"Median center residual: `{(extrinsic_best.get('center_error') or {}).get('median')}`",
        f"Median rotation residual deg: `{(extrinsic_best.get('rotation_error_deg') or {}).get('median')}`",
        "",
        "## Calibrated SLAM Init",
        "",
        f"Registered images: `{stats.get('registered_images', '')}`",
        f"Points: `{stats.get('points', '')}`",
        f"Observations: `{stats.get('observations', '')}`",
        f"Mean reprojection error px: `{stats.get('mean_reprojection_error_px', '')}`",
    ]
    (calib_output / "summary.md").write_text("\n".join(lines) + "\n")


def load_external_extrinsic(path: Path) -> tuple[np.ndarray, np.ndarray, float | None]:
    data = json.loads(path.read_text())
    if "r_slam_phone" not in data or "t_slam_phone" not in data:
        raise ValueError(f"extrinsic json must contain r_slam_phone and t_slam_phone: {path}")
    rot = np.asarray(data["r_slam_phone"], dtype=np.float64)
    trans = np.asarray(data["t_slam_phone"], dtype=np.float64)
    offset = float(data["offset"]) if "offset" in data else None
    return rot, trans, offset


def run_external_extrinsic_validation(args: argparse.Namespace) -> None:
    frame_manifest = args.output / "frame_manifest.json"
    database = args.output / "database.db"
    image_dir = args.output / "images"
    for required in (frame_manifest, database, image_dir):
        if not required.exists():
            raise FileNotFoundError(f"missing source artifact: {required}")
    frames = load_frame_manifest(frame_manifest)
    odom = load_odom(args.odom)
    rot, trans, offset = load_external_extrinsic(args.extrinsic_json)
    if args.external_offset is not None:
        offset = args.external_offset
    if offset is None:
        offset = args.offset_start
    validation_output = args.calibrated_output
    if args.force_offsets and validation_output.exists():
        shutil.rmtree(validation_output)
    validation_output.mkdir(parents=True, exist_ok=True)
    image_link = validation_output / "images"
    if image_link.exists() or image_link.is_symlink():
        image_link.unlink()
    image_link.symlink_to(image_dir, target_is_directory=True)
    validation_args = argparse.Namespace(**vars(args))
    validation_args.output = validation_output
    validation_args.image_dir = image_link
    validation_args.force_offsets = True
    validation_args.phone_label = "external_extrinsic"
    validation_args.phone_base_rotation = "identity"
    validation_args.phone_tx = validation_args.phone_ty = validation_args.phone_tz = 0.0
    validation_args.phone_roll = validation_args.phone_pitch = validation_args.phone_yaw = 0.0
    validation_args.phone_rotation_matrix = rot
    validation_args.phone_translation_vec = trans
    result = run_offset(validation_args, frames, database, odom, float(offset))
    (validation_output / "external_extrinsic_validation.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    stats = result.get("stats", {})
    lines = [
        "# External Extrinsic COLMAP Validation",
        "",
        f"Extrinsic: `{args.extrinsic_json}`",
        f"Offset: `{offset}`",
        f"Registered images: `{stats.get('registered_images', '')}`",
        f"Points: `{stats.get('points', '')}`",
        f"Observations: `{stats.get('observations', '')}`",
        f"Mean reprojection error px: `{stats.get('mean_reprojection_error_px', '')}`",
    ]
    (validation_output / "external_extrinsic_validation.md").write_text("\n".join(lines) + "\n")


def choose_best_calibrated(results: list[dict[str, Any]]) -> dict[str, Any] | None:
    ok = [item for item in results if item.get("status") == "ok"]
    if not ok:
        return None
    return sorted(
        ok,
        key=lambda item: (
            float((item.get("stats") or {}).get("registered_images", 0)),
            float((item.get("stats") or {}).get("points", 0)),
            -float((item.get("stats") or {}).get("mean_reprojection_error_px", 1e9)),
        ),
        reverse=True,
    )[0]


def run_visual_extrinsic_calib(args: argparse.Namespace) -> None:
    source_output = args.output
    calib_output = args.calib_output
    if args.force_calib and calib_output.exists():
        shutil.rmtree(calib_output)
    calib_output.mkdir(parents=True, exist_ok=True)
    frame_manifest = source_output / "frame_manifest.json"
    database = source_output / "database.db"
    image_dir = source_output / "images"
    for required in (frame_manifest, database, image_dir):
        if not required.exists():
            raise FileNotFoundError(f"missing required source artifact: {required}")
    frames = load_frame_manifest(frame_manifest)
    odom = load_odom(args.odom)
    print(f"[calib] source frames={len(frames)} image_dir={image_dir}")
    _, visual_text, visual_best = run_visual_mapper(args, source_output, calib_output)
    registered = int(visual_best.get("stats", {}).get("registered_images", 0))
    if registered < args.min_visual_registered:
        raise RuntimeError(f"visual mapper registered only {registered} images, need >= {args.min_visual_registered}")
    _, extrinsic_results = estimate_extrinsics_for_offsets(
        visual_text,
        frames,
        odom,
        args.offset_start,
        args.offset_end,
        args.offset_step,
        calib_output / "extrinsic_scan",
    )

    calibrated_root = calib_output / "slam_init_calibrated"
    calibrated_root.mkdir(parents=True, exist_ok=True)
    image_link = calibrated_root / "images"
    if image_link.exists() or image_link.is_symlink():
        image_link.unlink()
    image_link.symlink_to(image_dir, target_is_directory=True)
    calibrated_results: list[dict[str, Any]] = []
    valid_extrinsics = [
        item
        for item in extrinsic_results
        if item.get("status") == "ok" and item.get("scale", 0.0) > 0.0 and item.get("paired_images", 0) >= args.min_visual_registered
    ]
    for index, extrinsic in enumerate(valid_extrinsics, start=1):
        print(f"[calib] rerun calibrated SLAM init {index}/{len(valid_extrinsics)} offset={extrinsic['offset']:.3f}")
        calibrated_args = argparse.Namespace(**vars(args))
        calibrated_args.output = calibrated_root
        calibrated_args.image_dir = image_link
        calibrated_args.force_offsets = True
        calibrated_args.phone_label = "visual_calibrated"
        calibrated_args.phone_base_rotation = "identity"
        calibrated_args.phone_tx = calibrated_args.phone_ty = calibrated_args.phone_tz = 0.0
        calibrated_args.phone_roll = calibrated_args.phone_pitch = calibrated_args.phone_yaw = 0.0
        calibrated_args.phone_rotation_matrix = np.asarray(extrinsic["r_slam_phone"], dtype=np.float64)
        calibrated_args.phone_translation_vec = np.asarray(extrinsic["t_slam_phone"], dtype=np.float64)
        result = run_offset(calibrated_args, frames, database, odom, float(extrinsic["offset"]))
        result["extrinsic"] = extrinsic
        calibrated_results.append(result)
    calibrated_result = choose_best_calibrated(calibrated_results)
    if calibrated_result is None:
        raise RuntimeError("no calibrated SLAM-init rerun succeeded")
    best_extrinsic = calibrated_result["extrinsic"]
    best_path = calib_output / "best_extrinsic.json"
    best_path.write_text(json.dumps(best_extrinsic, indent=2, ensure_ascii=False))
    (calib_output / "calibrated_rerun_results.json").write_text(json.dumps(calibrated_results, indent=2, ensure_ascii=False))
    write_visual_extrinsic_summary(calib_output, visual_best, best_extrinsic, calibrated_result, calibrated_results)
    print(f"[calib] best_extrinsic={best_path}")
    print(f"[calib] summary={calib_output / 'summary.md'}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--video", type=Path)
    parser.add_argument("--odom", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--calib-output", type=Path)
    parser.add_argument("--calibrated-output", type=Path)
    parser.add_argument("--extrinsic-json", type=Path)
    parser.add_argument("--external-offset", type=float, default=None)
    parser.add_argument("--visual-extrinsic-calib", action="store_true")
    parser.add_argument("--force-calib", action="store_true")
    parser.add_argument("--min-visual-registered", type=int, default=int(os.environ.get("PHONE_MIN_VISUAL_REGISTERED", "30")))
    parser.add_argument("--sample-fps", type=float, default=float(os.environ.get("PHONE_SAMPLE_FPS", "2")))
    parser.add_argument("--offset-start", type=float, default=float(os.environ.get("PHONE_OFFSET_START", "-6.0")))
    parser.add_argument("--offset-end", type=float, default=float(os.environ.get("PHONE_OFFSET_END", "-4.0")))
    parser.add_argument("--offset-step", type=float, default=float(os.environ.get("PHONE_OFFSET_STEP", "0.1")))
    parser.add_argument("--temporal-neighbors", type=int, default=int(os.environ.get("PHONE_TEMPORAL_NEIGHBORS", "8")))
    parser.add_argument("--phone-focal", type=float, default=float(os.environ.get("PHONE_FOCAL", "0")))
    parser.add_argument("--phone-intrinsics-json", type=Path)
    parser.add_argument("--phone-tx", type=float, default=float(os.environ.get("PHONE_TX", "0")))
    parser.add_argument("--phone-ty", type=float, default=float(os.environ.get("PHONE_TY", "0")))
    parser.add_argument("--phone-tz", type=float, default=float(os.environ.get("PHONE_TZ", "0")))
    parser.add_argument("--phone-roll", type=float, default=float(os.environ.get("PHONE_ROLL", "0")))
    parser.add_argument("--phone-pitch", type=float, default=float(os.environ.get("PHONE_PITCH", "0")))
    parser.add_argument("--phone-yaw", type=float, default=float(os.environ.get("PHONE_YAW", "0")))
    parser.add_argument("--phone-base-rotation", choices=["identity", "flu_to_optical"], default=os.environ.get("PHONE_BASE_ROTATION", "identity"))
    parser.add_argument("--use-gpu", default=colmap_use_gpu_default())
    parser.add_argument("--sift-max-image-size", type=int, default=int(os.environ.get("SIFT_MAX_IMAGE_SIZE", "4096")))
    parser.add_argument("--sift-max-num-features", type=int, default=int(os.environ.get("SIFT_MAX_NUM_FEATURES", "8192")))
    parser.add_argument("--ba-iterations", type=int, default=int(os.environ.get("PHONE_BA_ITERATIONS", "8")))
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--force-features", action="store_true")
    parser.add_argument("--force-offsets", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.dataset = args.dataset.resolve()
    args.video = (args.video or find_default_video(args.dataset)).resolve()
    args.odom = (args.odom or args.dataset / "odom-realtime.csv").resolve()
    args.output = (args.output or args.dataset / "outputs" / "3dgs" / "phone_colmap_slam_init_4k_2hz_offset_scan").resolve()
    args.calib_output = (args.calib_output or args.dataset / "outputs" / "3dgs" / "phone_colmap_visual_extrinsic_calib_4k_2hz").resolve()
    args.calibrated_output = (args.calibrated_output or args.dataset / "outputs" / "3dgs" / "phone_colmap_external_extrinsic_validation").resolve()
    if args.extrinsic_json is not None:
        args.extrinsic_json = args.extrinsic_json.resolve()
    if args.force:
        args.force_features = True
        args.force_offsets = True
        args.force_calib = True
    args.output.mkdir(parents=True, exist_ok=True)

    print(f"[input] dataset={args.dataset}")
    print(f"[input] video={args.video}")
    print(f"[input] odom={args.odom}")
    print(f"[output] {args.output}")

    if args.visual_extrinsic_calib:
        print(f"[calib-output] {args.calib_output}")
        run_visual_extrinsic_calib(args)
        return
    if args.extrinsic_json is not None:
        print(f"[extrinsic-json] {args.extrinsic_json}")
        print(f"[calibrated-output] {args.calibrated_output}")
        run_external_extrinsic_validation(args)
        return

    frames = extract_frames(args.video, args.output / "images", args.output / "frame_manifest.json", args.sample_fps, args.force)
    if not frames:
        raise RuntimeError("no frames extracted")
    odom = load_odom(args.odom)
    print(f"[odom] samples={len(odom)}, rel_range=[{odom[0].time_rel_sec:.3f}, {odom[-1].time_rel_sec:.3f}]s")
    database = ensure_database(args, frames, frames[0].width, frames[0].height)

    count = int(round((args.offset_end - args.offset_start) / args.offset_step)) + 1
    offsets = [round(args.offset_start + i * args.offset_step, 10) for i in range(count)]
    print(f"[scan] offsets={offsets[0]:.3f}..{offsets[-1]:.3f}, n={len(offsets)}")
    results = []
    for offset in offsets:
        print(f"[scan] running offset {offset:.3f}s")
        result = run_offset(args, frames, database, odom, offset)
        print(f"[scan] {result['label']}: {result['status']}")
        results.append(result)

    best = choose_best(results)
    if best is not None:
        make_best_dataset(args, best, frames)
        print(f"[best] offset={best['offset']:.3f}s path={args.output / 'best'}")
    write_summary(args.output, results, best)
    print(f"[done] summary={args.output / 'phone_sync_scan_summary.md'}")


if __name__ == "__main__":
    main()
