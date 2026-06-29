#!/usr/bin/env python3
"""Prepare MetaCam DN-Splatter datasets with LiDAR and mono depth variants."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from build_lidar_init_dnsplatter_dataset import (
    crop_points,
    read_lidar_ply,
    write_binary_ply,
)


def qvec_to_rotmat(qvec: np.ndarray) -> np.ndarray:
    qvec = qvec / np.linalg.norm(qvec)
    w, x, y, z = qvec
    return np.array(
        [
            [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * z * x + 2 * w * y],
            [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
            [2 * z * x - 2 * w * y, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y],
        ],
        dtype=np.float64,
    )


def camera_center_from_w2c(qvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    return -qvec_to_rotmat(qvec).T @ tvec


def colmap_to_ns_c2w(qvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    rot = qvec_to_rotmat(qvec)
    center = -rot.T @ tvec
    colmap_to_opengl = np.diag([1.0, -1.0, -1.0])
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, :3] = rot.T @ colmap_to_opengl
    c2w[:3, 3] = center
    return c2w


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def hardlink_or_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def hardlink_or_copy_tree(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    for root, _, files in os.walk(src):
        root_path = Path(root)
        rel = root_path.relative_to(src)
        for filename in files:
            hardlink_or_copy_file(root_path / filename, dst / rel / filename)


def ensure_text_model(colmap_dataset: Path, model_txt: Path, colmap_bin: str) -> None:
    existing_txt = colmap_dataset / "reports" / "sparse_refined_txt"
    if (existing_txt / "cameras.txt").exists() and (existing_txt / "images.txt").exists():
        model_txt.mkdir(parents=True, exist_ok=True)
        for name in ("cameras.txt", "images.txt", "points3D.txt"):
            src = existing_txt / name
            if src.exists():
                hardlink_or_copy_file(src, model_txt / name)
        return

    source_model = colmap_dataset / "sparse" / "0"
    model_txt.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            colmap_bin,
            "model_converter",
            "--input_path",
            str(source_model),
            "--output_path",
            str(model_txt),
            "--output_type",
            "TXT",
        ],
        check=True,
    )


def read_cameras_txt(path: Path) -> dict[int, dict[str, Any]]:
    cameras: dict[int, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        camera_id = int(parts[0])
        model = parts[1]
        width = int(parts[2])
        height = int(parts[3])
        params = [float(value) for value in parts[4:]]
        if model in {"SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"}:
            fx = fy = params[0]
            cx = params[1]
            cy = params[2]
        elif model in {"PINHOLE", "OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV"}:
            fx, fy, cx, cy = params[:4]
        else:
            raise ValueError(f"Unsupported COLMAP camera model for DN-Splatter export: {model}")
        cameras[camera_id] = {
            "model": model,
            "w": width,
            "h": height,
            "fl_x": fx,
            "fl_y": fy,
            "cx": cx,
            "cy": cy,
        }
    if not cameras:
        raise ValueError(f"No cameras found in {path}")
    return cameras


def read_images_txt(path: Path) -> list[dict[str, Any]]:
    images: list[dict[str, Any]] = []
    lines = path.read_text(encoding="utf-8").splitlines()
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
        images.append(
            {
                "image_id": int(parts[0]),
                "qvec": qvec,
                "tvec": tvec,
                "camera_id": int(parts[8]),
                "name": parts[9],
                "center": camera_center_from_w2c(qvec, tvec),
                "c2w": colmap_to_ns_c2w(qvec, tvec),
            }
        )
        if idx < len(lines):
            idx += 1
    if not images:
        raise ValueError(f"No images found in {path}")
    return sorted(images, key=lambda item: item["name"])


def make_base_transforms(cameras: dict[int, dict[str, Any]], images: list[dict[str, Any]]) -> dict[str, Any]:
    frames: list[dict[str, Any]] = []
    for image in images:
        camera = cameras[image["camera_id"]]
        frame = {
            "file_path": f"images/{image['name']}",
            "transform_matrix": image["c2w"].tolist(),
            "fl_x": camera["fl_x"],
            "fl_y": camera["fl_y"],
            "cx": camera["cx"],
            "cy": camera["cy"],
            "w": camera["w"],
            "h": camera["h"],
            "camera_model": "OPENCV",
            "k1": 0.0,
            "k2": 0.0,
            "k3": 0.0,
            "p1": 0.0,
            "p2": 0.0,
        }
        frames.append(frame)

    first_camera = cameras[images[0]["camera_id"]]
    return {
        "camera_model": "OPENCV",
        "fl_x": first_camera["fl_x"],
        "fl_y": first_camera["fl_y"],
        "cx": first_camera["cx"],
        "cy": first_camera["cy"],
        "w": first_camera["w"],
        "h": first_camera["h"],
        "k1": 0.0,
        "k2": 0.0,
        "k3": 0.0,
        "p1": 0.0,
        "p2": 0.0,
        "orientation_override": "none",
        "ply_file_path": "lidar_seed.ply",
        "frames": frames,
    }


def project_points_opengl(
    points_world: np.ndarray,
    c2w: np.ndarray,
    intr: dict[str, float],
    min_depth: float,
    max_depth: float,
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    w2c = np.linalg.inv(c2w)
    width = int(intr["w"])
    height = int(intr["h"])
    us: list[np.ndarray] = []
    vs: list[np.ndarray] = []
    ds: list[np.ndarray] = []
    idxs: list[np.ndarray] = []
    for start in range(0, len(points_world), chunk_size):
        stop = min(start + chunk_size, len(points_world))
        pts = points_world[start:stop]
        hom = np.concatenate([pts, np.ones((len(pts), 1), dtype=pts.dtype)], axis=1)
        cam = (hom @ w2c.T)[:, :3]
        depth = -cam[:, 2]
        valid_depth = (depth > min_depth) & (depth < max_depth) & np.isfinite(depth)
        if not np.any(valid_depth):
            continue
        u = intr["fx"] * (cam[:, 0] / depth) + intr["cx"]
        v = intr["fy"] * (cam[:, 1] / depth) + intr["cy"]
        valid = valid_depth & np.isfinite(u) & np.isfinite(v) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
        if not np.any(valid):
            continue
        us.append(u[valid])
        vs.append(v[valid])
        ds.append(depth[valid])
        idxs.append(np.nonzero(valid)[0] + start)
    if not us:
        return (
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.int64),
        )
    return (
        np.concatenate(us).astype(np.float32),
        np.concatenate(vs).astype(np.float32),
        np.concatenate(ds).astype(np.float32),
        np.concatenate(idxs).astype(np.int64),
    )


def zbuffer_depth(u: np.ndarray, v: np.ndarray, depth: np.ndarray, height: int, width: int, radius: int) -> tuple[np.ndarray, int]:
    if len(depth) == 0:
        return np.zeros((height, width), dtype=np.float32), 0

    ui = np.floor(u).astype(np.int64)
    vi = np.floor(v).astype(np.int64)
    base_flat = vi * width + ui
    collisions = int(len(base_flat) - len(np.unique(base_flat)))

    if radius <= 0:
        flat_indices = base_flat
        flat_depths = depth
    else:
        index_chunks: list[np.ndarray] = []
        depth_chunks: list[np.ndarray] = []
        for dy in range(-radius, radius + 1):
            yy = vi + dy
            valid_y = (yy >= 0) & (yy < height)
            if not np.any(valid_y):
                continue
            for dx in range(-radius, radius + 1):
                xx = ui + dx
                valid = valid_y & (xx >= 0) & (xx < width)
                if not np.any(valid):
                    continue
                index_chunks.append(yy[valid] * width + xx[valid])
                depth_chunks.append(depth[valid])
        flat_indices = np.concatenate(index_chunks) if index_chunks else np.empty((0,), dtype=np.int64)
        flat_depths = np.concatenate(depth_chunks) if depth_chunks else np.empty((0,), dtype=np.float32)

    flat = np.full(height * width, np.inf, dtype=np.float32)
    np.minimum.at(flat, flat_indices, flat_depths)
    flat[~np.isfinite(flat)] = 0.0
    return flat.reshape(height, width), collisions


def summarize_depth(depth_map: np.ndarray) -> dict[str, Any]:
    nonzero = depth_map[depth_map > 0]
    if len(nonzero) == 0:
        return {"nonzero_pixels": 0, "nonzero_ratio": 0.0, "min_depth": None, "median_depth": None, "max_depth": None}
    return {
        "nonzero_pixels": int(len(nonzero)),
        "nonzero_ratio": float(len(nonzero) / depth_map.size),
        "min_depth": float(np.min(nonzero)),
        "median_depth": float(np.median(nonzero)),
        "max_depth": float(np.max(nonzero)),
    }


def build_lidar_seed(
    lidar_ply: Path,
    centers: np.ndarray,
    output_ply: Path,
    target_points: int,
    crop_margin_m: float,
) -> dict[str, Any]:
    print(f"Reading LiDAR PLY: {lidar_ply}", flush=True)
    xyz, rgb, input_points = read_lidar_ply(lidar_ply)
    print("Cropping LiDAR around camera trajectory", flush=True)
    xyz_crop, rgb_crop, crop_report = crop_points(xyz, rgb, centers, crop_margin_m)
    if len(xyz_crop) == 0:
        raise RuntimeError("No LiDAR points remain after camera-trajectory crop")
    if len(xyz_crop) > target_points:
        print(f"Deterministically sampling {target_points} / {len(xyz_crop)} cropped LiDAR points", flush=True)
        rng = np.random.default_rng(42)
        keep = np.sort(rng.choice(len(xyz_crop), size=target_points, replace=False))
        xyz_down = xyz_crop[keep]
        rgb_down = rgb_crop[keep]
    else:
        print(f"Using all {len(xyz_crop)} cropped LiDAR points", flush=True)
        xyz_down = xyz_crop
        rgb_down = rgb_crop
    write_binary_ply(output_ply, xyz_down, rgb_down)
    return {
        "input_points": int(input_points),
        "points_after_crop": int(len(xyz_crop)),
        "target_points": int(target_points),
        "output_points": int(len(xyz_down)),
        "sampling": "deterministic_random",
        "random_seed": 42,
        "crop": crop_report,
    }


def project_lidar_depths(
    dataset_root: Path,
    lidar_ply: Path,
    transforms: dict[str, Any],
    min_depth: float,
    max_depth: float,
    splat_radius: int,
    chunk_size: int,
) -> dict[str, Any]:
    print(f"Projecting LiDAR depth maps from: {lidar_ply}", flush=True)
    xyz, _, input_points = read_lidar_ply(lidar_ply)
    depth_dir = dataset_root / "sfm_depths_lidar"
    depth_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    skipped_low = 0
    visible_mask = np.zeros(len(xyz), dtype=bool)
    for idx, frame in enumerate(transforms["frames"]):
        if idx % 100 == 0:
            print(f"  projecting frame {idx + 1}/{len(transforms['frames'])}", flush=True)
        intr = {
            "fx": float(frame.get("fl_x", transforms["fl_x"])),
            "fy": float(frame.get("fl_y", transforms["fl_y"])),
            "cx": float(frame.get("cx", transforms["cx"])),
            "cy": float(frame.get("cy", transforms["cy"])),
            "w": int(frame.get("w", transforms["w"])),
            "h": int(frame.get("h", transforms["h"])),
        }
        stem = Path(frame["file_path"]).stem
        u, v, depth, point_idx = project_points_opengl(
            xyz,
            np.asarray(frame["transform_matrix"], dtype=np.float64),
            intr,
            min_depth,
            max_depth,
            chunk_size,
        )
        visible_mask[point_idx] = True
        depth_map, collisions = zbuffer_depth(u, v, depth, int(intr["h"]), int(intr["w"]), splat_radius)
        np.save(depth_dir / f"{stem}.npy", depth_map)
        summary = summarize_depth(depth_map)
        if summary["nonzero_pixels"] == 0:
            skipped_low += 1
        frame["depth_file_path"] = f"sfm_depths_lidar/{stem}.npy"
        frames.append(
            {
                "frame_index": idx,
                "image": frame["file_path"],
                "stem": stem,
                "projected_points": int(len(depth)),
                "zbuffer_collisions": int(collisions),
                "depth": summary,
            }
        )
    return {
        "input_lidar_points": int(input_points),
        "visible_lidar_points": int(np.count_nonzero(visible_mask)),
        "depth_dir": str(depth_dir),
        "frames": frames,
        "zero_depth_frames": int(skipped_low),
    }


def reuse_lidar_depths(dataset_root: Path, transforms: dict[str, Any]) -> dict[str, Any] | None:
    depth_dir = dataset_root / "sfm_depths_lidar"
    if not depth_dir.is_dir():
        return None
    depth_paths = list(depth_dir.glob("*.npy"))
    if len(depth_paths) < len(transforms["frames"]):
        return None
    frames = []
    zero_depth_frames = 0
    for idx, frame in enumerate(transforms["frames"]):
        stem = Path(frame["file_path"]).stem
        depth_path = depth_dir / f"{stem}.npy"
        if not depth_path.exists():
            return None
        frame["depth_file_path"] = f"sfm_depths_lidar/{stem}.npy"
        if idx < 16:
            depth_map = np.load(depth_path)
            summary = summarize_depth(depth_map)
            if summary["nonzero_pixels"] == 0:
                zero_depth_frames += 1
            frames.append({"frame_index": idx, "image": frame["file_path"], "stem": stem, "depth": summary})
    print(f"Reusing existing LiDAR depth maps: {depth_dir}", flush=True)
    return {
        "reused": True,
        "input_lidar_points": None,
        "visible_lidar_points": None,
        "depth_dir": str(depth_dir),
        "frames": frames,
        "zero_depth_frames": int(zero_depth_frames),
    }


def prepare_variant(
    variant: str,
    output_root: Path,
    source_images: Path,
    transforms: dict[str, Any],
    seed_ply: Path,
    force: bool,
) -> Path:
    dataset_root = output_root / "datasets" / variant
    if force and dataset_root.exists():
        shutil.rmtree(dataset_root)
    dataset_root.mkdir(parents=True, exist_ok=True)
    hardlink_or_copy_tree(source_images, dataset_root / "images")
    hardlink_or_copy_file(seed_ply, dataset_root / "lidar_seed.ply")
    save_json(dataset_root / "transforms.json", transforms)
    return dataset_root


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--colmap-dataset", type=Path, required=True)
    parser.add_argument("--aligned-lidar-ply", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--depth-source", choices=["both", "lidar", "mono"], default="both")
    parser.add_argument("--target-points", type=int, default=300_000)
    parser.add_argument("--crop-margin-m", type=float, default=80.0)
    parser.add_argument("--min-depth", type=float, default=0.05)
    parser.add_argument("--max-depth", type=float, default=30.0)
    parser.add_argument("--splat-radius", type=int, default=1)
    parser.add_argument("--projection-chunk-size", type=int, default=250_000)
    parser.add_argument("--colmap-bin", default="colmap")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    source_images = args.colmap_dataset / "images"
    if not source_images.is_dir():
        raise SystemExit(f"Missing images directory: {source_images}")
    if not args.aligned_lidar_ply.is_file():
        raise SystemExit(f"Missing aligned LiDAR PLY: {args.aligned_lidar_ply}")
    args.output.mkdir(parents=True, exist_ok=True)
    reports_dir = args.output / "reports"
    model_txt = reports_dir / "source_colmap_txt"
    ensure_text_model(args.colmap_dataset, model_txt, args.colmap_bin)

    cameras = read_cameras_txt(model_txt / "cameras.txt")
    images = read_images_txt(model_txt / "images.txt")
    transforms = make_base_transforms(cameras, images)
    centers = np.stack([image["center"] for image in images], axis=0)

    seed_ply = args.output / "common" / "lidar_seed.ply"
    if args.force or not seed_ply.exists():
        seed_report = build_lidar_seed(args.aligned_lidar_ply, centers, seed_ply, args.target_points, args.crop_margin_m)
    else:
        seed_report = {"reused": True, "path": str(seed_ply)}

    lidar_transforms = json.loads(json.dumps(transforms))
    lidar_root = prepare_variant("lidar_depth", args.output, source_images, lidar_transforms, seed_ply, args.force)
    projection_report = None if args.force else reuse_lidar_depths(lidar_root, lidar_transforms)
    if projection_report is None:
        projection_report = project_lidar_depths(
            lidar_root,
            seed_ply,
            lidar_transforms,
            args.min_depth,
            args.max_depth,
            args.splat_radius,
            args.projection_chunk_size,
        )
    save_json(lidar_root / "transforms.json", lidar_transforms)

    outputs: dict[str, str] = {"lidar_depth_dataset": str(lidar_root)}
    mono_root = None
    if args.depth_source in {"both", "mono"}:
        mono_transforms = json.loads(json.dumps(transforms))
        mono_root = prepare_variant("mono_depth", args.output, source_images, mono_transforms, seed_ply, args.force)
        hardlink_or_copy_tree(lidar_root / "sfm_depths_lidar", mono_root / "sfm_depths_lidar")
        outputs["mono_depth_dataset"] = str(mono_root)

    manifest = {
        "source_colmap_dataset": str(args.colmap_dataset),
        "aligned_lidar_ply": str(args.aligned_lidar_ply),
        "output": str(args.output),
        "depth_source": args.depth_source,
        "registered_images": int(len(images)),
        "coordinate_convention": "Nerfstudio/OpenGL c2w; LiDAR depth maps store camera-frame z-depth as -camera_z",
        "outputs": outputs,
        "lidar_seed": seed_report,
        "lidar_projection": projection_report,
    }
    save_json(args.output / "manifest.json", manifest)
    save_json(reports_dir / "prepare_dnsplatter_summary.json", manifest)
    console_summary = {
        "source_colmap_dataset": manifest["source_colmap_dataset"],
        "output": manifest["output"],
        "depth_source": manifest["depth_source"],
        "registered_images": manifest["registered_images"],
        "outputs": manifest["outputs"],
        "lidar_seed": manifest["lidar_seed"],
        "lidar_projection": {
            "input_lidar_points": projection_report["input_lidar_points"],
            "visible_lidar_points": projection_report["visible_lidar_points"],
            "depth_dir": projection_report["depth_dir"],
            "zero_depth_frames": projection_report["zero_depth_frames"],
        },
    }
    print(json.dumps(console_summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
