#!/usr/bin/env python3
"""Prepare a stereo pinhole COLMAP dataset from MetaCam SLAM outputs."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sqlite3
import struct
from bisect import bisect_left
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from tqdm import tqdm


LEFT_TOPIC = "/camera/left/jpeg"
RIGHT_TOPIC = "/camera/right/jpeg"
LEFT_ODOM_TOPIC = "image0_odom"
RIGHT_ODOM_TOPIC = "image1_odom"


@dataclass(frozen=True)
class CameraCalibration:
    name: str
    k: np.ndarray
    d: np.ndarray


@dataclass(frozen=True)
class PoseSample:
    timestamp: float
    t_c2w: np.ndarray
    q_c2w_xyzw: np.ndarray


@dataclass
class PreparedImage:
    image_id: int
    name: str
    side: str
    camera_id: int
    timestamp: float
    slot: int
    qvec_wxyz: list[float]
    tvec: list[float]
    source_topic: str
    pose_topic: str
    pose_t0: float
    pose_t1: float
    bracket_gap_ms: float
    nearest_pose_gap_ms: float


def import_runtime_deps():
    try:
        import cv2  # type: ignore
        from rosbags.highlevel import AnyReader  # type: ignore
    except ImportError as exc:
        raise SystemExit(
            "Missing runtime dependency. Install/use an environment with opencv-python and rosbags."
        ) from exc
    return cv2, AnyReader


def stamp_to_sec(stamp: Any) -> float:
    nsec = getattr(stamp, "nanosec", getattr(stamp, "nsec", 0))
    return float(stamp.sec) + float(nsec) * 1e-9


def normalize_quat(q: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(q)
    if norm == 0:
        raise ValueError("zero-length quaternion")
    return q / norm


def quat_xyzw_to_rotmat(q: np.ndarray) -> np.ndarray:
    x, y, z, w = normalize_quat(q)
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


def rotmat_to_qvec_wxyz(rot: np.ndarray) -> np.ndarray:
    rxx, ryx, rzx, rxy, ryy, rzy, rxz, ryz, rzz = rot.flat
    k = (
        np.array(
            [
                [rxx - ryy - rzz, 0, 0, 0],
                [ryx + rxy, ryy - rxx - rzz, 0, 0],
                [rzx + rxz, rzy + ryz, rzz - rxx - ryy, 0],
                [ryz - rzy, rzx - rxz, rxy - ryx, rxx + ryy + rzz],
            ],
            dtype=np.float64,
        )
        / 3.0
    )
    eigvals, eigvecs = np.linalg.eigh(k)
    qvec = eigvecs[[3, 0, 1, 2], np.argmax(eigvals)]
    if qvec[0] < 0:
        qvec *= -1
    return qvec


def qvec_wxyz_to_rotmat(qvec: np.ndarray) -> np.ndarray:
    w, x, y, z = normalize_quat(qvec)
    return np.array(
        [
            [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * z * x + 2 * w * y],
            [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
            [2 * z * x - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y],
        ],
        dtype=np.float64,
    )


def slerp_xyzw(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    q0 = normalize_quat(q0)
    q1 = normalize_quat(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    dot = float(np.clip(dot, -1.0, 1.0))
    if dot > 0.9995:
        return normalize_quat((1.0 - alpha) * q0 + alpha * q1)
    theta = math.acos(dot)
    sin_theta = math.sin(theta)
    w0 = math.sin((1.0 - alpha) * theta) / sin_theta
    w1 = math.sin(alpha * theta) / sin_theta
    return normalize_quat(w0 * q0 + w1 * q1)


def load_calibration(path: Path, reference_width: int, reference_height: int, image_width: int, image_height: int) -> dict[str, CameraCalibration]:
    data = json.loads(path.read_text())
    cameras: dict[str, CameraCalibration] = {}
    for camera in data["cameras"]:
        name = camera["name"]
        intrinsic = camera["intrinsic"]
        distortion = camera["distortion"]["params"]
        camera_reference_width = reference_width if reference_width > 0 else int(camera.get("width", image_width))
        camera_reference_height = reference_height if reference_height > 0 else int(camera.get("height", image_height))
        sx = image_width / float(camera_reference_width)
        sy = image_height / float(camera_reference_height)
        k = np.array(
            [
                [intrinsic["fl_x"] * sx, 0.0, intrinsic["cx"] * sx],
                [0.0, intrinsic["fl_y"] * sy, intrinsic["cy"] * sy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        d = np.array([distortion["k1"], distortion["k2"], distortion["k3"], distortion["k4"]], dtype=np.float64)
        cameras[name] = CameraCalibration(name=name, k=k, d=d)
    for required in ("left", "right"):
        if required not in cameras:
            raise ValueError(f"calibration is missing camera {required!r}")
    return cameras


def image_size_from_bag(raw_bag: Path) -> tuple[int, int]:
    from io import BytesIO

    from PIL import Image

    _, AnyReader = import_runtime_deps()
    with AnyReader([raw_bag]) as reader:
        for connection, _, rawdata in reader.messages():
            if connection.topic in (LEFT_TOPIC, RIGHT_TOPIC):
                msg = reader.deserialize(rawdata, connection.msgtype)
                image = Image.open(BytesIO(bytes(msg.data)))
                return image.size
    raise RuntimeError(f"no compressed stereo images found in {raw_bag}")


def load_pose_samples(camera_bag: Path) -> dict[str, list[PoseSample]]:
    _, AnyReader = import_runtime_deps()
    samples = {LEFT_ODOM_TOPIC: [], RIGHT_ODOM_TOPIC: []}
    with AnyReader([camera_bag]) as reader:
        for connection, _, rawdata in reader.messages():
            if connection.topic not in samples:
                continue
            msg = reader.deserialize(rawdata, connection.msgtype)
            pose = msg.pose.pose
            samples[connection.topic].append(
                PoseSample(
                    timestamp=stamp_to_sec(msg.header.stamp),
                    t_c2w=np.array([pose.position.x, pose.position.y, pose.position.z], dtype=np.float64),
                    q_c2w_xyzw=np.array(
                        [
                            pose.orientation.x,
                            pose.orientation.y,
                            pose.orientation.z,
                            pose.orientation.w,
                        ],
                        dtype=np.float64,
                    ),
                )
            )
    for topic, topic_samples in samples.items():
        topic_samples.sort(key=lambda item: item.timestamp)
        if len(topic_samples) < 2:
            raise RuntimeError(f"not enough pose samples on {topic}: {len(topic_samples)}")
    return samples


def interpolate_pose(
    samples: list[PoseSample],
    timestamp: float,
    max_bracket_gap_ms: float,
    max_nearest_pose_gap_ms: float,
) -> tuple[np.ndarray, np.ndarray, float, float, float, float]:
    timestamps = [sample.timestamp for sample in samples]
    idx = bisect_left(timestamps, timestamp)
    if idx <= 0 or idx >= len(samples):
        raise ValueError("outside pose time range")
    before = samples[idx - 1]
    after = samples[idx]
    span = after.timestamp - before.timestamp
    if span <= 0:
        raise ValueError("non-monotonic pose timestamps")
    bracket_gap_ms = span * 1000.0
    nearest_pose_gap_ms = min(abs(timestamp - before.timestamp), abs(after.timestamp - timestamp)) * 1000.0
    if bracket_gap_ms > max_bracket_gap_ms:
        raise ValueError(f"bracket gap {bracket_gap_ms:.3f}ms exceeds {max_bracket_gap_ms:.3f}ms")
    if nearest_pose_gap_ms > max_nearest_pose_gap_ms:
        raise ValueError(f"nearest pose gap {nearest_pose_gap_ms:.3f}ms exceeds {max_nearest_pose_gap_ms:.3f}ms")
    alpha = (timestamp - before.timestamp) / span
    t_c2w = (1.0 - alpha) * before.t_c2w + alpha * after.t_c2w
    q_c2w = slerp_xyzw(before.q_c2w_xyzw, after.q_c2w_xyzw, alpha)
    return t_c2w, q_c2w, before.timestamp, after.timestamp, bracket_gap_ms, nearest_pose_gap_ms


def c2w_to_colmap_w2c(t_c2w: np.ndarray, q_c2w_xyzw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r_c2w = quat_xyzw_to_rotmat(q_c2w_xyzw)
    r_w2c = r_c2w.T
    t_w2c = -r_w2c @ t_c2w
    q_wxyz = rotmat_to_qvec_wxyz(r_w2c)
    return q_wxyz, t_w2c


def build_virtual_intrinsics(output_size: int, fov_deg: float) -> np.ndarray:
    focal = output_size / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
    center = output_size / 2.0
    return np.array([[focal, 0.0, center], [0.0, focal, center], [0.0, 0.0, 1.0]], dtype=np.float64)


def make_rectify_maps(calibration: CameraCalibration, virtual_k: np.ndarray, output_size: int):
    cv2, _ = import_runtime_deps()
    return cv2.fisheye.initUndistortRectifyMap(
        calibration.k,
        calibration.d.reshape(4, 1),
        np.eye(3),
        virtual_k,
        (output_size, output_size),
        cv2.CV_32FC1,
    )


def write_cameras_text(path: Path, output_size: int, virtual_k: np.ndarray) -> None:
    fx, fy, cx, cy = virtual_k[0, 0], virtual_k[1, 1], virtual_k[0, 2], virtual_k[1, 2]
    with path.open("w") as file:
        file.write("# Camera list with one line of data per camera:\n")
        file.write("#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        file.write("# Number of cameras: 2\n")
        file.write(f"1 PINHOLE {output_size} {output_size} {fx:.17g} {fy:.17g} {cx:.17g} {cy:.17g}\n")
        file.write(f"2 PINHOLE {output_size} {output_size} {fx:.17g} {fy:.17g} {cx:.17g} {cy:.17g}\n")


def write_images_text(path: Path, records: list[PreparedImage], image_id_by_name: dict[str, int] | None = None) -> None:
    with path.open("w") as file:
        file.write("# Image list with two lines of data per image:\n")
        file.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        file.write("#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
        file.write(f"# Number of images: {len(records)}, mean observations per image: 0\n")
        for record in records:
            image_id = image_id_by_name[record.name] if image_id_by_name is not None else record.image_id
            q = " ".join(f"{value:.17g}" for value in record.qvec_wxyz)
            t = " ".join(f"{value:.17g}" for value in record.tvec)
            file.write(f"{image_id} {q} {t} {record.camera_id} {record.name}\n\n")


def write_empty_points3d_text(path: Path) -> None:
    with path.open("w") as file:
        file.write("# 3D point list with one line of data per point:\n")
        file.write("#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
        file.write("# Number of points: 0, mean track length: 0\n")


def write_model_text(model_dir: Path, records: list[PreparedImage], output_size: int, virtual_k: np.ndarray, image_id_by_name: dict[str, int] | None = None) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    write_cameras_text(model_dir / "cameras.txt", output_size, virtual_k)
    write_images_text(model_dir / "images.txt", records, image_id_by_name)
    write_empty_points3d_text(model_dir / "points3D.txt")


def read_manifest(path: Path) -> tuple[list[PreparedImage], int, np.ndarray]:
    data = json.loads(path.read_text())
    records = [PreparedImage(**item) for item in data["images"]]
    output_size = int(data["virtual_camera"]["width"])
    params = data["virtual_camera"]["params"]
    virtual_k = np.array([[params["fx"], 0.0, params["cx"]], [0.0, params["fy"], params["cy"]], [0.0, 0.0, 1.0]], dtype=np.float64)
    return records, output_size, virtual_k


def read_database_image_ids(database_path: Path) -> dict[str, int]:
    with sqlite3.connect(database_path) as db:
        rows = db.execute("select image_id, name from images").fetchall()
    return {name: int(image_id) for image_id, name in rows}


def sync_database_cameras(database_path: Path, records: list[PreparedImage], output_size: int, virtual_k: np.ndarray) -> None:
    params_blob = struct.pack("<dddd", float(virtual_k[0, 0]), float(virtual_k[1, 1]), float(virtual_k[0, 2]), float(virtual_k[1, 2]))
    camera_id_by_name = {record.name: record.camera_id for record in records}
    with sqlite3.connect(database_path) as db:
        db.execute("delete from cameras")
        for camera_id in (1, 2):
            db.execute(
                "insert into cameras(camera_id, model, width, height, params, prior_focal_length) values (?, ?, ?, ?, ?, ?)",
                (camera_id, 1, output_size, output_size, params_blob, 1),
            )
        for name, camera_id in camera_id_by_name.items():
            db.execute("update images set camera_id = ? where name = ?", (camera_id, name))
        db.commit()


def prepare(args: argparse.Namespace) -> None:
    cv2, AnyReader = import_runtime_deps()
    raw_bag = args.raw_bag
    camera_bag = args.camera_bag
    calibration_path = args.calibration
    output_dir = args.output
    image_dir = output_dir / "images"
    reports_dir = output_dir / "reports"
    sparse_pre_db = output_dir / "sparse_init_pre_db"

    print("[prepare] Step 1/6: checking output directories")
    if output_dir.exists() and args.force:
        shutil.rmtree(output_dir)
    image_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    print("[prepare] Step 2/6: reading image size and calibration")
    image_width, image_height = image_size_from_bag(raw_bag)
    calibrations = load_calibration(
        calibration_path,
        args.calib_reference_width,
        args.calib_reference_height,
        image_width,
        image_height,
    )
    virtual_k = build_virtual_intrinsics(args.output_size, args.fov)
    maps = {
        "left": make_rectify_maps(calibrations["left"], virtual_k, args.output_size),
        "right": make_rectify_maps(calibrations["right"], virtual_k, args.output_size),
    }
    print(
        "[prepare] Source image: "
        f"{image_width}x{image_height}, virtual pinhole: {args.output_size}x{args.output_size}, fov={args.fov}"
    )

    print("[prepare] Step 3/6: loading FAST-LIVO odometry")
    pose_samples = load_pose_samples(camera_bag)
    print(
        "[prepare] Pose samples: "
        f"left={len(pose_samples[LEFT_ODOM_TOPIC])}, right={len(pose_samples[RIGHT_ODOM_TOPIC])}"
    )
    pose_by_side = {"left": pose_samples[LEFT_ODOM_TOPIC], "right": pose_samples[RIGHT_ODOM_TOPIC]}
    pose_topic_by_side = {"left": LEFT_ODOM_TOPIC, "right": RIGHT_ODOM_TOPIC}
    topic_by_side = {"left": LEFT_TOPIC, "right": RIGHT_TOPIC}
    side_by_topic = {LEFT_TOPIC: "left", RIGHT_TOPIC: "right"}
    camera_id_by_side = {"left": 1, "right": 2}

    first_image_timestamp: float | None = None
    print("[prepare] Step 4/6: finding first stereo image timestamp")
    with AnyReader([raw_bag]) as reader:
        for connection, _, rawdata in reader.messages():
            if connection.topic in side_by_topic:
                msg = reader.deserialize(rawdata, connection.msgtype)
                first_image_timestamp = stamp_to_sec(msg.header.stamp)
                break
    if first_image_timestamp is None:
        raise RuntimeError(f"no images found in {raw_bag}")

    period = 1.0 / args.sample_fps
    seen_slots = {"left": set(), "right": set()}
    records: list[PreparedImage] = []
    rejects: list[dict[str, Any]] = []

    print("[prepare] Step 5/6: extracting, sampling, undistorting, and time-aligning stereo images")
    print(f"[prepare] Sampling rate: {args.sample_fps} Hz per camera")
    with AnyReader([raw_bag]) as reader:
        total_messages = reader.message_count
        progress = tqdm(reader.messages(), total=total_messages, desc="prepare images", unit="msg")
        for connection, _, rawdata in progress:
            if connection.topic not in side_by_topic:
                continue
            side = side_by_topic[connection.topic]
            msg = reader.deserialize(rawdata, connection.msgtype)
            timestamp = stamp_to_sec(msg.header.stamp)
            slot = int(math.floor((timestamp - first_image_timestamp) / period + 1e-6))
            if slot in seen_slots[side]:
                continue
            seen_slots[side].add(slot)
            try:
                t_c2w, q_c2w, pose_t0, pose_t1, bracket_gap_ms, nearest_pose_gap_ms = interpolate_pose(
                    pose_by_side[side],
                    timestamp,
                    args.max_bracket_gap_ms,
                    args.max_nearest_pose_gap_ms,
                )
            except ValueError as exc:
                rejects.append(
                    {
                        "side": side,
                        "timestamp": timestamp,
                        "slot": slot,
                        "reason": str(exc),
                    }
                )
                continue

            encoded = np.frombuffer(bytes(msg.data), dtype=np.uint8)
            image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if image is None:
                rejects.append({"side": side, "timestamp": timestamp, "slot": slot, "reason": "jpeg decode failed"})
                continue
            mapx, mapy = maps[side]
            pinhole = cv2.remap(image, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            qvec, tvec = c2w_to_colmap_w2c(t_c2w, q_c2w)
            name = f"{slot:06d}_{side}_{timestamp:.9f}.png"
            cv2.imwrite(str(image_dir / name), pinhole)
            records.append(
                PreparedImage(
                    image_id=len(records) + 1,
                    name=name,
                    side=side,
                    camera_id=camera_id_by_side[side],
                    timestamp=timestamp,
                    slot=slot,
                    qvec_wxyz=[float(value) for value in qvec],
                    tvec=[float(value) for value in tvec],
                    source_topic=topic_by_side[side],
                    pose_topic=pose_topic_by_side[side],
                    pose_t0=pose_t0,
                    pose_t1=pose_t1,
                    bracket_gap_ms=bracket_gap_ms,
                    nearest_pose_gap_ms=nearest_pose_gap_ms,
                )
            )
            if len(records) % 100 == 0:
                progress.set_postfix(accepted=len(records), rejected=len(rejects), side=side)

    records.sort(key=lambda item: (item.slot, 0 if item.side == "left" else 1, item.timestamp))
    for idx, record in enumerate(records, start=1):
        record.image_id = idx

    if not records:
        raise RuntimeError("no images were accepted; check pose/image timestamps and thresholds")

    manifest = {
        "raw_bag": str(raw_bag),
        "camera_bag": str(camera_bag),
        "calibration": str(calibration_path),
        "sample_fps": args.sample_fps,
        "fov_deg": args.fov,
        "source_image_size": {"width": image_width, "height": image_height},
        "calib_reference_size": {"width": args.calib_reference_width, "height": args.calib_reference_height},
        "virtual_camera": {
            "model": "PINHOLE",
            "width": args.output_size,
            "height": args.output_size,
            "params": {
                "fx": float(virtual_k[0, 0]),
                "fy": float(virtual_k[1, 1]),
                "cx": float(virtual_k[0, 2]),
                "cy": float(virtual_k[1, 2]),
            },
        },
        "images": [record.__dict__ for record in records],
        "rejects": rejects,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))

    print("[prepare] Step 6/6: writing reports and initial COLMAP text model")
    for side in ("left", "right"):
        with (reports_dir / f"trajectory_tum_{side}.txt").open("w") as file:
            for record in records:
                if record.side != side:
                    continue
                rot_w2c = qvec_wxyz_to_rotmat(np.array(record.qvec_wxyz, dtype=np.float64))
                t_w2c = np.array(record.tvec, dtype=np.float64)
                rot_c2w = rot_w2c.T
                t_c2w = -rot_c2w @ t_w2c
                q_c2w_wxyz = rotmat_to_qvec_wxyz(rot_c2w)
                file.write(
                    f"{record.timestamp:.9f} {t_c2w[0]:.17g} {t_c2w[1]:.17g} {t_c2w[2]:.17g} "
                    f"{q_c2w_wxyz[1]:.17g} {q_c2w_wxyz[2]:.17g} {q_c2w_wxyz[3]:.17g} {q_c2w_wxyz[0]:.17g}\n"
                )

    gaps = np.array([record.nearest_pose_gap_ms for record in records], dtype=np.float64)
    side_counts = {side: sum(1 for record in records if record.side == side) for side in ("left", "right")}
    summary = {
        "accepted_images": len(records),
        "accepted_by_side": side_counts,
        "rejected_images": len(rejects),
        "max_nearest_pose_gap_ms": float(np.max(gaps)),
        "mean_nearest_pose_gap_ms": float(np.mean(gaps)),
        "median_nearest_pose_gap_ms": float(np.median(gaps)),
        "max_bracket_gap_ms": float(max(record.bracket_gap_ms for record in records)),
        "sample_fps": args.sample_fps,
        "fov_deg": args.fov,
    }
    (reports_dir / "pose_alignment_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    write_model_text(sparse_pre_db, records, args.output_size, virtual_k)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def write_init(args: argparse.Namespace) -> None:
    records, output_size, virtual_k = read_manifest(args.manifest)
    image_id_by_name = read_database_image_ids(args.database)
    missing = sorted({record.name for record in records} - set(image_id_by_name))
    if missing:
        raise SystemExit(f"database is missing {len(missing)} prepared images; first missing: {missing[:5]}")
    sync_database_cameras(args.database, records, output_size, virtual_k)
    write_model_text(args.output, records, output_size, virtual_k, image_id_by_name)


def read_images_text(path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    images: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    lines = path.read_text().splitlines()
    idx = 0
    while idx < len(lines):
        line = lines[idx].strip()
        idx += 1
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 10:
            continue
        qvec = np.array([float(value) for value in parts[1:5]], dtype=np.float64)
        tvec = np.array([float(value) for value in parts[5:8]], dtype=np.float64)
        name = parts[9]
        images[name] = (qvec, tvec)
        if idx < len(lines):
            idx += 1
    return images


def camera_center_from_w2c(qvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    rot_w2c = qvec_wxyz_to_rotmat(qvec)
    return -rot_w2c.T @ tvec


def rotation_delta_deg(qvec_a: np.ndarray, qvec_b: np.ndarray) -> float:
    rot_a = qvec_wxyz_to_rotmat(qvec_a)
    rot_b = qvec_wxyz_to_rotmat(qvec_b)
    delta = rot_b.T @ rot_a
    cos_angle = float(np.clip((np.trace(delta) - 1.0) / 2.0, -1.0, 1.0))
    return math.degrees(math.acos(cos_angle))


def compare_models(args: argparse.Namespace) -> None:
    init_images = read_images_text(args.init_model / "images.txt")
    refined_images = read_images_text(args.refined_model / "images.txt")
    common = sorted(set(init_images) & set(refined_images))
    if not common:
        raise SystemExit("no common image names between init and refined models")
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
            "max": float(np.max(trans_deltas)),
            "mean": float(np.mean(trans_deltas)),
            "median": float(np.median(trans_deltas)),
        },
        "rotation_delta_deg": {
            "max": float(np.max(rot_deltas)),
            "mean": float(np.mean(rot_deltas)),
            "median": float(np.median(rot_deltas)),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))


def build_parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    subparsers = root.add_subparsers(dest="command")

    prepare_parser = subparsers.add_parser("prepare", help="extract pinhole stereo images and pre-database init model")
    prepare_parser.add_argument("--raw-bag", type=Path, required=True)
    prepare_parser.add_argument("--camera-bag", type=Path, required=True)
    prepare_parser.add_argument("--calibration", type=Path, required=True)
    prepare_parser.add_argument("--output", type=Path, required=True)
    prepare_parser.add_argument("--sample-fps", type=float, default=5.0)
    prepare_parser.add_argument("--fov", type=float, default=140.0)
    prepare_parser.add_argument("--output-size", type=int, default=1024)
    prepare_parser.add_argument("--calib-reference-width", type=int, default=0, help="Calibration reference width. Use 0 to read per-camera width from calibration.json.")
    prepare_parser.add_argument("--calib-reference-height", type=int, default=0, help="Calibration reference height. Use 0 to read per-camera height from calibration.json.")
    prepare_parser.add_argument("--max-bracket-gap-ms", type=float, default=150.0)
    prepare_parser.add_argument("--max-nearest-pose-gap-ms", type=float, default=80.0)
    prepare_parser.add_argument("--force", action="store_true")
    prepare_parser.set_defaults(func=prepare)

    write_init_parser = subparsers.add_parser("write-init", help="rewrite COLMAP init model with database image ids")
    write_init_parser.add_argument("--manifest", type=Path, required=True)
    write_init_parser.add_argument("--database", type=Path, required=True)
    write_init_parser.add_argument("--output", type=Path, required=True)
    write_init_parser.set_defaults(func=write_init)

    compare_parser = subparsers.add_parser("compare", help="compare initial and refined COLMAP text models")
    compare_parser.add_argument("--init-model", type=Path, required=True)
    compare_parser.add_argument("--refined-model", type=Path, required=True)
    compare_parser.add_argument("--output", type=Path, required=True)
    compare_parser.set_defaults(func=compare_models)

    return root


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command is None:
        parser.print_help()
        raise SystemExit(2)
    args.func(args)


if __name__ == "__main__":
    main()
