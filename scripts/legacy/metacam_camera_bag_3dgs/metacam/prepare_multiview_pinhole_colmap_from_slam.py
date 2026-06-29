#!/usr/bin/env python3
"""Prepare multi-view pinhole COLMAP data from MetaCam fisheye SLAM outputs."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sqlite3
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
from tqdm import tqdm

from prepare_stereo_pinhole_colmap_from_slam import (
    LEFT_ODOM_TOPIC,
    LEFT_TOPIC,
    RIGHT_ODOM_TOPIC,
    RIGHT_TOPIC,
    CameraCalibration,
    camera_center_from_w2c,
    c2w_to_colmap_w2c,
    image_size_from_bag,
    import_runtime_deps,
    interpolate_pose,
    load_calibration,
    load_pose_samples,
    qvec_wxyz_to_rotmat,
    read_database_image_ids,
    read_images_text,
    rotmat_to_qvec_wxyz,
    rotation_delta_deg,
    stamp_to_sec,
)


VIEW_ANGLES = {
    "center": (0.0, 0.0),
    "left": (-45.0, 0.0),
    "right": (45.0, 0.0),
    "up": (0.0, 45.0),
    "down": (0.0, -45.0),
}


@dataclass
class PreparedView:
    image_id: int
    name: str
    side: str
    view: str
    camera_id: int
    physical_key: str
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


def rotation_x(deg: float) -> np.ndarray:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def rotation_y(deg: float) -> np.ndarray:
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def view_rotation_physical_from_virtual(view: str) -> np.ndarray:
    if view not in VIEW_ANGLES:
        raise ValueError(f"unknown view {view!r}; known views: {sorted(VIEW_ANGLES)}")
    yaw_deg, pitch_deg = VIEW_ANGLES[view]
    return rotation_y(yaw_deg) @ rotation_x(pitch_deg)


def virtual_intrinsics(output_size: int, view_fov: float) -> np.ndarray:
    focal = output_size / (2.0 * math.tan(math.radians(view_fov) / 2.0))
    center = output_size / 2.0
    return np.array([[focal, 0.0, center], [0.0, focal, center], [0.0, 0.0, 1.0]], dtype=np.float64)


def distorted_theta(theta: float, distortion: np.ndarray) -> float:
    k1, k2, k3, k4 = distortion.tolist()
    theta2 = theta * theta
    return theta * (1.0 + k1 * theta2 + k2 * theta2**2 + k3 * theta2**3 + k4 * theta2**4)


def native_output_size(calibrations: dict[str, CameraCalibration], view_fov: float, max_upsample: float) -> int:
    half_fov = math.radians(view_fov) / 2.0
    spans = []
    for calibration in calibrations.values():
        theta_d = distorted_theta(half_fov, calibration.d)
        span_x = 2.0 * calibration.k[0, 0] * theta_d
        span_y = 2.0 * calibration.k[1, 1] * theta_d
        spans.append(min(span_x, span_y))
    output_size = int(math.floor(min(spans) * max_upsample / 32.0) * 32)
    return max(output_size, 64)


def resolve_output_size(value: str, calibrations: dict[str, CameraCalibration], view_fov: float, max_upsample: float) -> int:
    if value.lower() in {"auto", "native", "no-upsample"}:
        return native_output_size(calibrations, view_fov, max_upsample)
    output_size = int(value)
    if output_size <= 0:
        raise ValueError("--output-size must be positive or 'auto'")
    return output_size


def build_fisheye_remap(
    calibration: CameraCalibration,
    output_size: int,
    virtual_k: np.ndarray,
    rot_physical_from_virtual: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    grid_x, grid_y = np.meshgrid(
        np.arange(output_size, dtype=np.float32),
        np.arange(output_size, dtype=np.float32),
    )
    x = (grid_x.astype(np.float64) - virtual_k[0, 2]) / virtual_k[0, 0]
    y = (grid_y.astype(np.float64) - virtual_k[1, 2]) / virtual_k[1, 1]
    z = np.ones_like(x)
    rays_virtual = np.stack([x, y, z], axis=-1)
    rays_virtual /= np.linalg.norm(rays_virtual, axis=-1, keepdims=True)
    rays_physical = rays_virtual @ rot_physical_from_virtual.T

    px = rays_physical[..., 0]
    py = rays_physical[..., 1]
    pz = rays_physical[..., 2]
    radius = np.sqrt(px * px + py * py)
    theta = np.arctan2(radius, pz)
    k1, k2, k3, k4 = calibration.d.tolist()
    theta2 = theta * theta
    theta_d = theta * (1.0 + k1 * theta2 + k2 * theta2**2 + k3 * theta2**3 + k4 * theta2**4)
    scale = np.divide(theta_d, radius, out=np.zeros_like(theta_d), where=radius > 1e-12)
    mx = px * scale
    my = py * scale

    map_x = (calibration.k[0, 0] * mx + calibration.k[0, 2]).astype(np.float32)
    map_y = (calibration.k[1, 1] * my + calibration.k[1, 2]).astype(np.float32)
    valid = pz > 0.0
    map_x[~valid] = -1.0
    map_y[~valid] = -1.0
    return map_x, map_y


def camera_id_map(views: list[str]) -> dict[tuple[str, str], int]:
    ids: dict[tuple[str, str], int] = {}
    camera_id = 1
    for side in ("left", "right"):
        for view in views:
            ids[(side, view)] = camera_id
            camera_id += 1
    return ids


def write_cameras_text(path: Path, output_size: int, virtual_k: np.ndarray, camera_ids: dict[tuple[str, str], int]) -> None:
    fx, fy, cx, cy = virtual_k[0, 0], virtual_k[1, 1], virtual_k[0, 2], virtual_k[1, 2]
    with path.open("w") as file:
        file.write("# Camera list with one line of data per camera:\n")
        file.write("#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        file.write(f"# Number of cameras: {len(camera_ids)}\n")
        for (_, _), camera_id in sorted(camera_ids.items(), key=lambda item: item[1]):
            file.write(f"{camera_id} PINHOLE {output_size} {output_size} {fx:.17g} {fy:.17g} {cx:.17g} {cy:.17g}\n")


def write_images_text(path: Path, records: list[PreparedView], image_id_by_name: dict[str, int] | None = None) -> None:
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
    path.write_text(
        "# 3D point list with one line of data per point:\n"
        "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n"
        "# Number of points: 0, mean track length: 0\n"
    )


def write_model_text(
    model_dir: Path,
    records: list[PreparedView],
    output_size: int,
    virtual_k: np.ndarray,
    camera_ids: dict[tuple[str, str], int],
    image_id_by_name: dict[str, int] | None = None,
) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    write_cameras_text(model_dir / "cameras.txt", output_size, virtual_k, camera_ids)
    write_images_text(model_dir / "images.txt", records, image_id_by_name)
    write_empty_points3d_text(model_dir / "points3D.txt")


def create_contact_sheet(image_dir: Path, records: list[PreparedView], output_path: Path) -> None:
    if not records:
        return
    by_view: dict[str, list[PreparedView]] = {}
    for record in records:
        by_view.setdefault(record.view, []).append(record)
    selected: list[PreparedView] = []
    for view in VIEW_ANGLES:
        items = by_view.get(view, [])
        if items:
            selected.append(items[len(items) // 2])
    selected = selected[:10]
    thumbs = []
    for record in selected:
        image = Image.open(image_dir / record.name).convert("RGB")
        image.thumbnail((240, 240))
        canvas = Image.new("RGB", (240, 270), "white")
        canvas.paste(image, ((240 - image.width) // 2, 0))
        ImageDraw.Draw(canvas).text((4, 246), f"{record.side}_{record.view}", fill=(0, 0, 0))
        thumbs.append(canvas)
    cols = min(5, len(thumbs))
    rows = int(math.ceil(len(thumbs) / cols))
    sheet = Image.new("RGB", (cols * 240, rows * 270), "white")
    for idx, thumb in enumerate(thumbs):
        sheet.paste(thumb, ((idx % cols) * 240, (idx // cols) * 270))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path, quality=95)


def read_manifest(path: Path) -> tuple[list[PreparedView], int, np.ndarray, dict[tuple[str, str], int]]:
    data = json.loads(path.read_text())
    records = [PreparedView(**item) for item in data["images"]]
    output_size = int(data["virtual_camera"]["width"])
    params = data["virtual_camera"]["params"]
    virtual_k = np.array([[params["fx"], 0.0, params["cx"]], [0.0, params["fy"], params["cy"]], [0.0, 0.0, 1.0]], dtype=np.float64)
    ids = {(item["side"], item["view"]): int(item["camera_id"]) for item in data["cameras"]}
    return records, output_size, virtual_k, ids


def sync_database_cameras(database_path: Path, records: list[PreparedView], output_size: int, virtual_k: np.ndarray, camera_ids: dict[tuple[str, str], int]) -> None:
    params_blob = struct.pack("<dddd", float(virtual_k[0, 0]), float(virtual_k[1, 1]), float(virtual_k[0, 2]), float(virtual_k[1, 2]))
    camera_id_by_name = {record.name: record.camera_id for record in records}
    with sqlite3.connect(database_path) as db:
        db.execute("delete from cameras")
        for camera_id in sorted(camera_ids.values()):
            db.execute(
                "insert into cameras(camera_id, model, width, height, params, prior_focal_length) values (?, ?, ?, ?, ?, ?)",
                (camera_id, 1, output_size, output_size, params_blob, 1),
            )
        for name, camera_id in camera_id_by_name.items():
            db.execute("update images set camera_id = ? where name = ?", (camera_id, name))
        db.commit()


def prepare(args: argparse.Namespace) -> None:
    cv2, AnyReader = import_runtime_deps()
    output_dir = args.output
    image_dir = output_dir / "images"
    reports_dir = output_dir / "reports"
    sparse_pre_db = output_dir / "sparse_init_pre_db"
    views = [item.strip() for item in args.views.split(",") if item.strip()]
    for view in views:
        if view not in VIEW_ANGLES:
            raise SystemExit(f"Unknown view {view!r}; valid: {','.join(VIEW_ANGLES)}")

    if output_dir.exists() and args.force:
        shutil.rmtree(output_dir)
    image_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    print("[prepare-mv] Step 1/6: reading image size and calibration")
    image_width, image_height = image_size_from_bag(args.raw_bag)
    calibrations = load_calibration(
        args.calibration,
        args.calib_reference_width,
        args.calib_reference_height,
        image_width,
        image_height,
    )
    output_size = resolve_output_size(args.output_size, calibrations, args.view_fov, args.max_upsample)
    virtual_k = virtual_intrinsics(output_size, args.view_fov)
    camera_ids = camera_id_map(views)
    remap = {
        (side, view): build_fisheye_remap(calibrations[side], output_size, virtual_k, view_rotation_physical_from_virtual(view))
        for side in ("left", "right")
        for view in views
    }
    print(f"[prepare-mv] Source image: {image_width}x{image_height}, output={output_size}, view_fov={args.view_fov}, views={views}")

    print("[prepare-mv] Step 2/6: loading FAST-LIVO odometry")
    pose_samples = load_pose_samples(args.camera_bag)
    pose_by_side = {"left": pose_samples[LEFT_ODOM_TOPIC], "right": pose_samples[RIGHT_ODOM_TOPIC]}
    pose_topic_by_side = {"left": LEFT_ODOM_TOPIC, "right": RIGHT_ODOM_TOPIC}
    topic_by_side = {"left": LEFT_TOPIC, "right": RIGHT_TOPIC}
    side_by_topic = {LEFT_TOPIC: "left", RIGHT_TOPIC: "right"}

    print("[prepare-mv] Step 3/6: finding first stereo image timestamp")
    first_image_timestamp: float | None = None
    with AnyReader([args.raw_bag]) as reader:
        for connection, _, rawdata in reader.messages():
            if connection.topic in side_by_topic:
                try:
                    msg = reader.deserialize(rawdata, connection.msgtype)
                except Exception:
                    continue
                first_image_timestamp = stamp_to_sec(msg.header.stamp)
                break
    if first_image_timestamp is None:
        raise RuntimeError(f"no images found in {args.raw_bag}")

    period = 1.0 / args.sample_fps
    seen_slots = {"left": set(), "right": set()}
    records: list[PreparedView] = []
    rejects: list[dict[str, Any]] = []
    print("[prepare-mv] Step 4/6: extracting sampled fisheye frames into virtual pinhole views")
    with AnyReader([args.raw_bag]) as reader:
        progress = tqdm(reader.messages(), total=reader.message_count, desc="prepare multiview", unit="msg")
        for connection, _, rawdata in progress:
            if connection.topic not in side_by_topic:
                continue
            side = side_by_topic[connection.topic]
            try:
                msg = reader.deserialize(rawdata, connection.msgtype)
            except Exception as exc:
                rejects.append({"side": side, "timestamp": None, "slot": None, "reason": f"deserialize failed: {exc}"})
                continue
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
                rejects.append({"side": side, "timestamp": timestamp, "slot": slot, "reason": str(exc)})
                continue

            encoded = np.frombuffer(bytes(msg.data), dtype=np.uint8)
            image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
            if image is None:
                rejects.append({"side": side, "timestamp": timestamp, "slot": slot, "reason": "jpeg decode failed"})
                continue

            q_phys_w2c, t_unused = c2w_to_colmap_w2c(t_c2w, q_c2w)
            del t_unused
            r_world_physical = qvec_wxyz_to_rotmat(q_phys_w2c).T
            physical_key = f"{slot:06d}_{side}_{timestamp:.9f}"
            for view in views:
                r_world_virtual = r_world_physical @ view_rotation_physical_from_virtual(view)
                q_virtual_w2c = rotmat_to_qvec_wxyz(r_world_virtual.T)
                t_virtual_w2c = -(r_world_virtual.T @ t_c2w)
                map_x, map_y = remap[(side, view)]
                pinhole = cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
                name = f"{slot:06d}_{side}_{view}_{timestamp:.9f}.png"
                cv2.imwrite(str(image_dir / name), pinhole)
                records.append(
                    PreparedView(
                        image_id=len(records) + 1,
                        name=name,
                        side=side,
                        view=view,
                        camera_id=camera_ids[(side, view)],
                        physical_key=physical_key,
                        timestamp=timestamp,
                        slot=slot,
                        qvec_wxyz=[float(value) for value in q_virtual_w2c],
                        tvec=[float(value) for value in t_virtual_w2c],
                        source_topic=topic_by_side[side],
                        pose_topic=pose_topic_by_side[side],
                        pose_t0=pose_t0,
                        pose_t1=pose_t1,
                        bracket_gap_ms=bracket_gap_ms,
                        nearest_pose_gap_ms=nearest_pose_gap_ms,
                    )
                )
            if len(records) % 250 == 0:
                progress.set_postfix(accepted=len(records), rejected=len(rejects), side=side)

    view_order = {view: idx for idx, view in enumerate(views)}
    records.sort(key=lambda item: (item.slot, 0 if item.side == "left" else 1, view_order[item.view], item.timestamp))
    for idx, record in enumerate(records, start=1):
        record.image_id = idx
    if not records:
        raise RuntimeError("no images were accepted; check timestamps and thresholds")

    print("[prepare-mv] Step 5/6: writing manifest and reports")
    cameras = [
        {"camera_id": camera_id, "side": side, "view": view}
        for (side, view), camera_id in sorted(camera_ids.items(), key=lambda item: item[1])
    ]
    manifest = {
        "raw_bag": str(args.raw_bag),
        "camera_bag": str(args.camera_bag),
        "calibration": str(args.calibration),
        "sample_fps": args.sample_fps,
        "view_fov_deg": args.view_fov,
        "views": views,
        "source_image_size": {"width": image_width, "height": image_height},
        "calib_reference_size": {"width": args.calib_reference_width, "height": args.calib_reference_height},
        "requested_output_size": args.output_size,
        "max_upsample": args.max_upsample,
        "virtual_camera": {
            "model": "PINHOLE",
            "width": output_size,
            "height": output_size,
            "params": {
                "fx": float(virtual_k[0, 0]),
                "fy": float(virtual_k[1, 1]),
                "cx": float(virtual_k[0, 2]),
                "cy": float(virtual_k[1, 2]),
            },
        },
        "cameras": cameras,
        "images": [record.__dict__ for record in records],
        "rejects": rejects,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    gaps = np.array([record.nearest_pose_gap_ms for record in records], dtype=np.float64)
    side_counts = {side: sum(1 for record in records if record.side == side) for side in ("left", "right")}
    view_counts = {view: sum(1 for record in records if record.view == view) for view in views}
    physical_keys = {record.physical_key for record in records}
    summary = {
        "accepted_images": len(records),
        "accepted_physical_frames": len(physical_keys),
        "accepted_by_side": side_counts,
        "accepted_by_view": view_counts,
        "rejected_physical_frames": len(rejects),
        "max_nearest_pose_gap_ms": float(np.max(gaps)),
        "mean_nearest_pose_gap_ms": float(np.mean(gaps)),
        "median_nearest_pose_gap_ms": float(np.median(gaps)),
        "max_bracket_gap_ms": float(max(record.bracket_gap_ms for record in records)),
        "sample_fps": args.sample_fps,
        "view_fov_deg": args.view_fov,
    }
    (reports_dir / "pose_alignment_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    create_contact_sheet(image_dir, records, reports_dir / "multiview_contact_sheet.jpg")

    print("[prepare-mv] Step 6/6: writing initial COLMAP text model")
    write_model_text(sparse_pre_db, records, output_size, virtual_k, camera_ids)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def write_init(args: argparse.Namespace) -> None:
    records, output_size, virtual_k, camera_ids = read_manifest(args.manifest)
    image_id_by_name = read_database_image_ids(args.database)
    missing = sorted({record.name for record in records} - set(image_id_by_name))
    if missing:
        raise SystemExit(f"database is missing {len(missing)} prepared images; first missing: {missing[:5]}")
    sync_database_cameras(args.database, records, output_size, virtual_k, camera_ids)
    write_model_text(args.output, records, output_size, virtual_k, camera_ids, image_id_by_name)


def physical_key_from_name(name: str) -> str:
    parts = Path(name).stem.split("_")
    if len(parts) < 4:
        return name
    return f"{parts[0]}_{parts[1]}_{parts[-1]}"


def compare_models(args: argparse.Namespace) -> None:
    init_images = read_images_text(args.init_model / "images.txt")
    refined_images = read_images_text(args.refined_model / "images.txt")
    common = sorted(set(init_images) & set(refined_images))
    if not common:
        raise SystemExit("no common image names between init and refined models")
    trans_deltas = []
    rot_deltas = []
    centers_by_key: dict[str, list[np.ndarray]] = {}
    for name in common:
        init_q, init_t = init_images[name]
        refined_q, refined_t = refined_images[name]
        init_center = camera_center_from_w2c(init_q, init_t)
        refined_center = camera_center_from_w2c(refined_q, refined_t)
        trans_deltas.append(float(np.linalg.norm(init_center - refined_center)))
        rot_deltas.append(rotation_delta_deg(init_q, refined_q))
        centers_by_key.setdefault(physical_key_from_name(name), []).append(refined_center)
    spreads = []
    for centers in centers_by_key.values():
        if len(centers) < 2:
            continue
        stacked = np.stack(centers, axis=0)
        mean = stacked.mean(axis=0)
        spreads.append(float(np.max(np.linalg.norm(stacked - mean, axis=1))))
    report = {
        "common_images": len(common),
        "init_images": len(init_images),
        "refined_images": len(refined_images),
        "physical_groups": len(centers_by_key),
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
        "virtual_center_spread_m": {
            "max": float(np.max(spreads)) if spreads else 0.0,
            "mean": float(np.mean(spreads)) if spreads else 0.0,
            "median": float(np.median(spreads)) if spreads else 0.0,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))


def write_pairs(args: argparse.Namespace) -> None:
    records, _, _, _ = read_manifest(args.manifest)
    by_slot: dict[int, list[PreparedView]] = {}
    by_slot_side_view: dict[tuple[int, str, str], PreparedView] = {}
    for record in records:
        by_slot.setdefault(record.slot, []).append(record)
        by_slot_side_view[(record.slot, record.side, record.view)] = record
    slots = sorted(by_slot)
    pairs: set[tuple[str, str]] = set()

    def add_pair(a: PreparedView, b: PreparedView) -> None:
        if a.name == b.name:
            return
        pair = tuple(sorted((a.name, b.name)))
        pairs.add(pair)

    for slot in slots:
        items = sorted(by_slot[slot], key=lambda item: (item.side, item.view))
        for idx, item_a in enumerate(items):
            for item_b in items[idx + 1 :]:
                add_pair(item_a, item_b)

    for slot in slots:
        for dt in range(1, args.temporal_neighbors + 1):
            next_slot = slot + dt
            if next_slot not in by_slot:
                continue
            for side in ("left", "right"):
                for view in args.views:
                    a = by_slot_side_view.get((slot, side, view))
                    b = by_slot_side_view.get((next_slot, side, view))
                    if a is not None and b is not None:
                        add_pair(a, b)
            if args.temporal_center_cross:
                for side in ("left", "right"):
                    center_a = by_slot_side_view.get((slot, side, "center"))
                    center_b = by_slot_side_view.get((next_slot, side, "center"))
                    if center_a is None or center_b is None:
                        continue
                    for item in by_slot[next_slot]:
                        if item.side == side:
                            add_pair(center_a, item)
                    for item in by_slot[slot]:
                        if item.side == side:
                            add_pair(item, center_b)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as file:
        for name_a, name_b in sorted(pairs):
            file.write(f"{name_a} {name_b}\n")
    report = {
        "images": len(records),
        "slots": len(slots),
        "pairs": len(pairs),
        "temporal_neighbors": args.temporal_neighbors,
        "temporal_center_cross": bool(args.temporal_center_cross),
    }
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))


def build_parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    subparsers = root.add_subparsers(dest="command")

    prepare_parser = subparsers.add_parser("prepare")
    prepare_parser.add_argument("--raw-bag", type=Path, required=True)
    prepare_parser.add_argument("--camera-bag", type=Path, required=True)
    prepare_parser.add_argument("--calibration", type=Path, required=True)
    prepare_parser.add_argument("--output", type=Path, required=True)
    prepare_parser.add_argument("--sample-fps", type=float, default=2.0)
    prepare_parser.add_argument("--view-fov", type=float, default=90.0)
    prepare_parser.add_argument("--output-size", default="1024", help="Virtual pinhole image size in pixels, or 'auto'/'native' to avoid upsampling.")
    prepare_parser.add_argument("--max-upsample", type=float, default=1.0, help="When --output-size=auto, cap output pixels to this multiple of the source fisheye sampling.")
    prepare_parser.add_argument("--views", default="center,left,right,up,down")
    prepare_parser.add_argument("--calib-reference-width", type=int, default=0, help="Calibration reference width. Use 0 to read per-camera width from calibration.json.")
    prepare_parser.add_argument("--calib-reference-height", type=int, default=0, help="Calibration reference height. Use 0 to read per-camera height from calibration.json.")
    prepare_parser.add_argument("--max-bracket-gap-ms", type=float, default=150.0)
    prepare_parser.add_argument("--max-nearest-pose-gap-ms", type=float, default=80.0)
    prepare_parser.add_argument("--force", action="store_true")
    prepare_parser.set_defaults(func=prepare)

    write_init_parser = subparsers.add_parser("write-init")
    write_init_parser.add_argument("--manifest", type=Path, required=True)
    write_init_parser.add_argument("--database", type=Path, required=True)
    write_init_parser.add_argument("--output", type=Path, required=True)
    write_init_parser.set_defaults(func=write_init)

    compare_parser = subparsers.add_parser("compare")
    compare_parser.add_argument("--init-model", type=Path, required=True)
    compare_parser.add_argument("--refined-model", type=Path, required=True)
    compare_parser.add_argument("--output", type=Path, required=True)
    compare_parser.set_defaults(func=compare_models)

    pairs_parser = subparsers.add_parser("write-pairs")
    pairs_parser.add_argument("--manifest", type=Path, required=True)
    pairs_parser.add_argument("--output", type=Path, required=True)
    pairs_parser.add_argument("--report", type=Path)
    pairs_parser.add_argument("--temporal-neighbors", type=int, default=2)
    pairs_parser.add_argument("--temporal-center-cross", action="store_true")
    pairs_parser.add_argument("--views", nargs="+", default=list(VIEW_ANGLES))
    pairs_parser.set_defaults(func=write_pairs)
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
