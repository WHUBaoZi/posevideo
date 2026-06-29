#!/usr/bin/env python3
"""Build a DN-Splatter dataset with LiDAR points as COLMAP initialization."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
from tqdm import tqdm


PLY_TYPES = {
    "char": ("i1", 1),
    "uchar": ("u1", 1),
    "int8": ("i1", 1),
    "uint8": ("u1", 1),
    "short": ("<i2", 2),
    "ushort": ("<u2", 2),
    "int16": ("<i2", 2),
    "uint16": ("<u2", 2),
    "int": ("<i4", 4),
    "uint": ("<u4", 4),
    "int32": ("<i4", 4),
    "uint32": ("<u4", 4),
    "float": ("<f4", 4),
    "float32": ("<f4", 4),
    "double": ("<f8", 8),
    "float64": ("<f8", 8),
}


def qvec_to_rotmat(qvec: np.ndarray) -> np.ndarray:
    qvec = qvec / np.linalg.norm(qvec)
    w, x, y, z = qvec
    return np.array(
        [
            [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * z * x + 2 * w * y],
            [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
            [2 * z * x - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y],
        ],
        dtype=np.float64,
    )


def camera_center_from_w2c(qvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    return -qvec_to_rotmat(qvec).T @ tvec


def read_colmap_centers(images_txt: Path) -> np.ndarray:
    centers: list[np.ndarray] = []
    lines = images_txt.read_text().splitlines()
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
        centers.append(camera_center_from_w2c(qvec, tvec))
        if idx < len(lines):
            idx += 1
    if not centers:
        raise ValueError(f"No image poses found in {images_txt}")
    return np.stack(centers, axis=0)


def convert_model_to_text(colmap_bin: str, model_path: Path, output_path: Path) -> None:
    output_path.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            colmap_bin,
            "model_converter",
            "--input_path",
            str(model_path),
            "--output_path",
            str(output_path),
            "--output_type",
            "TXT",
        ],
        check=True,
    )


def parse_ply_header(path: Path) -> tuple[int, list[tuple[str, str]], int]:
    with path.open("rb") as file:
        header = bytearray()
        while True:
            line = file.readline()
            if not line:
                raise ValueError("PLY header ended unexpectedly")
            header.extend(line)
            if line.strip() == b"end_header":
                break
        header_end = file.tell()
    text = header.decode("ascii")
    if "format binary_little_endian 1.0" not in text:
        raise ValueError("Only binary_little_endian PLY is supported")
    vertex_count = None
    properties: list[tuple[str, str]] = []
    in_vertex = False
    for raw_line in text.splitlines():
        parts = raw_line.split()
        if not parts:
            continue
        if parts[:2] == ["element", "vertex"]:
            vertex_count = int(parts[2])
            in_vertex = True
            continue
        if parts[0] == "element" and parts[1] != "vertex":
            in_vertex = False
            continue
        if in_vertex and parts[0] == "property" and len(parts) == 3:
            properties.append((parts[2], parts[1]))
    if vertex_count is None:
        raise ValueError("PLY has no vertex element")
    for name in ("x", "y", "z"):
        if not any(prop_name == name for prop_name, _ in properties):
            raise ValueError(f"PLY must contain property {name}")
    return vertex_count, properties, header_end


def dtype_from_properties(properties: list[tuple[str, str]]) -> np.dtype:
    fields = []
    for name, type_name in properties:
        if type_name not in PLY_TYPES:
            raise ValueError(f"Unsupported PLY property type: {type_name} {name}")
        fields.append((name, PLY_TYPES[type_name][0]))
    return np.dtype(fields)


def read_lidar_ply(path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    vertex_count, properties, header_end = parse_ply_header(path)
    dtype = dtype_from_properties(properties)
    with path.open("rb") as file:
        file.seek(header_end)
        data = np.fromfile(file, dtype=dtype, count=vertex_count)
    xyz = np.stack([data["x"], data["y"], data["z"]], axis=1).astype(np.float32)
    if all(name in data.dtype.names for name in ("red", "green", "blue")):
        rgb = np.stack([data["red"], data["green"], data["blue"]], axis=1).astype(np.uint8)
    elif all(name in data.dtype.names for name in ("r", "g", "b")):
        rgb = np.stack([data["r"], data["g"], data["b"]], axis=1).astype(np.uint8)
    else:
        rgb = np.full((xyz.shape[0], 3), 127, dtype=np.uint8)
    return xyz, rgb, vertex_count


def crop_points(
    xyz: np.ndarray,
    rgb: np.ndarray,
    centers: np.ndarray,
    crop_radius_m: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    scene_center = centers.mean(axis=0).astype(np.float32)
    camera_radius = float(np.max(np.linalg.norm(centers - scene_center, axis=1)))
    keep_radius = camera_radius + crop_radius_m
    dist = np.linalg.norm(xyz - scene_center, axis=1)
    mask = np.isfinite(dist) & (dist <= keep_radius)
    return xyz[mask], rgb[mask], {
        "scene_center_x": float(scene_center[0]),
        "scene_center_y": float(scene_center[1]),
        "scene_center_z": float(scene_center[2]),
        "camera_radius_m": camera_radius,
        "crop_margin_m": float(crop_radius_m),
        "keep_radius_m": float(keep_radius),
    }


def voxel_count(xyz: np.ndarray, voxel_size: float, xyz_min: np.ndarray) -> int:
    ijk = np.floor((xyz - xyz_min) / voxel_size).astype(np.int64)
    dims = ijk.max(axis=0) + 1
    keys = ijk[:, 0] + ijk[:, 1] * dims[0] + ijk[:, 2] * dims[0] * dims[1]
    return int(np.unique(keys).shape[0])


def choose_voxel_size(xyz: np.ndarray, target_points: int) -> tuple[float, int]:
    xyz_min = xyz.min(axis=0)
    extent = np.maximum(xyz.max(axis=0) - xyz_min, 1e-3)
    volume = float(np.prod(extent))
    base = max((volume / max(target_points, 1)) ** (1.0 / 3.0), 1e-3)
    lo = base / 16.0
    hi = base * 16.0
    best_size = base
    best_count = voxel_count(xyz, base, xyz_min)
    for _ in range(18):
        mid = math.sqrt(lo * hi)
        count = voxel_count(xyz, mid, xyz_min)
        if abs(count - target_points) < abs(best_count - target_points):
            best_size = mid
            best_count = count
        if count > target_points:
            lo = mid
        else:
            hi = mid
    return best_size, best_count


def voxel_downsample(xyz: np.ndarray, rgb: np.ndarray, voxel_size: float) -> tuple[np.ndarray, np.ndarray]:
    xyz_min = xyz.min(axis=0)
    ijk = np.floor((xyz - xyz_min) / voxel_size).astype(np.int64)
    dims = ijk.max(axis=0) + 1
    keys = ijk[:, 0] + ijk[:, 1] * dims[0] + ijk[:, 2] * dims[0] * dims[1]
    order = np.argsort(keys, kind="mergesort")
    keys_sorted = keys[order]
    starts = np.r_[0, np.flatnonzero(keys_sorted[1:] != keys_sorted[:-1]) + 1]
    counts = np.diff(np.r_[starts, keys_sorted.shape[0]]).astype(np.float32)
    xyz_sorted = xyz[order].astype(np.float64)
    rgb_sorted = rgb[order].astype(np.float64)
    xyz_down = np.add.reduceat(xyz_sorted, starts, axis=0) / counts[:, None]
    rgb_down = np.add.reduceat(rgb_sorted, starts, axis=0) / counts[:, None]
    return xyz_down.astype(np.float32), np.clip(np.rint(rgb_down), 0, 255).astype(np.uint8)


def write_binary_ply(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {xyz.shape[0]}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    data = np.empty(xyz.shape[0], dtype=dtype)
    data["x"], data["y"], data["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    data["red"], data["green"], data["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as file:
        file.write(header)
        data.tofile(file)
    tmp.replace(path)


def write_points3d_binary(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as file:
        file.write(struct.pack("<Q", xyz.shape[0]))
        for idx in tqdm(range(xyz.shape[0]), desc="write points3D.bin", unit="pt"):
            file.write(struct.pack("<QdddBBBdQ", idx + 1, float(xyz[idx, 0]), float(xyz[idx, 1]), float(xyz[idx, 2]), int(rgb[idx, 0]), int(rgb[idx, 1]), int(rgb[idx, 2]), 1.0, 0))
    tmp.replace(path)


def sanitize_images_binary(source: Path, destination: Path) -> None:
    with source.open("rb") as src, destination.open("wb") as dst:
        num_images = struct.unpack("<Q", src.read(8))[0]
        dst.write(struct.pack("<Q", num_images))
        for _ in range(num_images):
            image_id = struct.unpack("<i", src.read(4))[0]
            qvec = struct.unpack("<dddd", src.read(32))
            tvec = struct.unpack("<ddd", src.read(24))
            camera_id = struct.unpack("<i", src.read(4))[0]
            name_bytes = bytearray()
            while True:
                char = src.read(1)
                if not char:
                    raise ValueError(f"Unexpected EOF while reading image name from {source}")
                if char == b"\x00":
                    break
                name_bytes.extend(char)
            num_points2d = struct.unpack("<Q", src.read(8))[0]
            points2d = [struct.unpack("<ddq", src.read(24)) for _ in range(num_points2d)]

            dst.write(struct.pack("<i", image_id))
            dst.write(struct.pack("<dddd", *qvec))
            dst.write(struct.pack("<ddd", *tvec))
            dst.write(struct.pack("<i", camera_id))
            dst.write(bytes(name_bytes))
            dst.write(b"\x00")
            dst.write(struct.pack("<Q", num_points2d))
            for x, y, _ in points2d:
                dst.write(struct.pack("<ddq", x, y, -1))


def sanitize_images_text(source: Path, destination: Path) -> None:
    lines = source.read_text().splitlines()
    output: list[str] = []
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        output.append(line)
        idx += 1
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or len(stripped.split()) < 10:
            continue
        if idx >= len(lines):
            break
        parts = lines[idx].split()
        sanitized = []
        for point_idx in range(0, len(parts), 3):
            if point_idx + 2 >= len(parts):
                break
            sanitized.extend([parts[point_idx], parts[point_idx + 1], "-1"])
        output.append(" ".join(sanitized))
        idx += 1
    destination.write_text("\n".join(output) + "\n")


def hardlink_or_copy_tree(src: Path, dst: Path, force: bool) -> None:
    if force and dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for root, _, files in os.walk(src):
        root_path = Path(root)
        rel = root_path.relative_to(src)
        out_dir = dst / rel
        out_dir.mkdir(parents=True, exist_ok=True)
        for filename in files:
            src_file = root_path / filename
            dst_file = out_dir / filename
            if dst_file.exists():
                continue
            try:
                os.link(src_file, dst_file)
            except OSError:
                shutil.copy2(src_file, dst_file)


def copy_model_with_lidar_points(source_model: Path, output_model: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    output_model.mkdir(parents=True, exist_ok=True)
    for ext in (".bin", ".txt"):
        src = source_model / f"cameras{ext}"
        if src.exists():
            shutil.copy2(src, output_model / src.name)
    if (source_model / "images.bin").exists():
        sanitize_images_binary(source_model / "images.bin", output_model / "images.bin")
    if (source_model / "images.txt").exists():
        sanitize_images_text(source_model / "images.txt", output_model / "images.txt")
    write_points3d_binary(output_model / "points3D.bin", xyz, rgb)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--colmap-dataset", type=Path, required=True, help="Refined COLMAP dataset root containing images/ and sparse/0/")
    parser.add_argument("--aligned-lidar-ply", type=Path, required=True, help="LiDAR PLY already aligned to refined COLMAP coordinates")
    parser.add_argument("--output", type=Path, required=True, help="Output DN-Splatter dataset directory")
    parser.add_argument("--target-points", type=int, default=0, help="Override automatic target point count")
    parser.add_argument("--min-points", type=int, default=300_000)
    parser.add_argument("--max-points", type=int, default=1_500_000)
    parser.add_argument("--points-per-image", type=int, default=600)
    parser.add_argument("--crop-margin-m", type=float, default=80.0, help="Keep LiDAR points within camera-trajectory radius plus this margin")
    parser.add_argument("--colmap-bin", default="colmap")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    source_images = args.colmap_dataset / "images"
    source_model = args.colmap_dataset / "sparse" / "0"
    if not source_images.is_dir():
        raise SystemExit(f"Missing images directory: {source_images}")
    if not source_model.is_dir():
        raise SystemExit(f"Missing COLMAP sparse model: {source_model}")
    if args.output.exists() and args.force:
        shutil.rmtree(args.output)
    if args.output.exists() and any(args.output.iterdir()) and not args.force:
        raise SystemExit(f"Output already exists and is not empty: {args.output}. Use --force to rebuild.")

    reports_dir = args.output / "reports"
    model_text_dir = reports_dir / "source_model_txt"
    print("Step 1/6: converting source COLMAP model to text")
    convert_model_to_text(args.colmap_bin, source_model, model_text_dir)
    centers = read_colmap_centers(model_text_dir / "images.txt")
    registered_images = int(centers.shape[0])
    target_points = args.target_points or max(args.min_points, min(args.max_points, registered_images * args.points_per_image))

    print("Step 2/6: linking images")
    hardlink_or_copy_tree(source_images, args.output / "images", args.force)

    print("Step 3/6: reading aligned LiDAR PLY")
    xyz, rgb, input_points = read_lidar_ply(args.aligned_lidar_ply)

    print("Step 4/6: cropping LiDAR points around camera trajectory")
    xyz_crop, rgb_crop, crop_report = crop_points(xyz, rgb, centers, args.crop_margin_m)
    if xyz_crop.shape[0] == 0:
        raise SystemExit("No LiDAR points remain after cropping")
    crop_count = int(xyz_crop.shape[0])
    del xyz, rgb

    print("Step 5/6: voxel downsampling")
    voxel_size, estimated_count = choose_voxel_size(xyz_crop, target_points)
    xyz_down, rgb_down = voxel_downsample(xyz_crop, rgb_crop, voxel_size)
    del xyz_crop, rgb_crop

    print("Step 6/6: writing DN-Splatter dataset")
    write_binary_ply(args.output / "lidar_seed.ply", xyz_down, rgb_down)
    copy_model_with_lidar_points(source_model, args.output / "colmap" / "sparse" / "0", xyz_down, rgb_down)

    report = {
        "source_colmap_dataset": str(args.colmap_dataset),
        "aligned_lidar_ply": str(args.aligned_lidar_ply),
        "output": str(args.output),
        "registered_images": registered_images,
        "points_per_image": args.points_per_image,
        "target_points": int(target_points),
        "input_lidar_points": int(input_points),
        "points_after_crop": crop_count,
        "output_points": int(xyz_down.shape[0]),
        "voxel_size_m": float(voxel_size),
        "estimated_voxel_count": int(estimated_count),
        "crop": crop_report,
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "lidar_init_summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
