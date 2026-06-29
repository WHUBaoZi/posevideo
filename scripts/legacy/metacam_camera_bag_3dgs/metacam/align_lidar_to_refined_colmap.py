#!/usr/bin/env python3
"""Align a LiDAR PLY from SLAM coordinates to refined COLMAP coordinates.

The transform is estimated from camera centers:

    refined_colmap_center ~= scale * R * slam_init_center + t

Then the same Sim3 is applied to every LiDAR point.
"""

from __future__ import annotations

import argparse
import json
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
    rot_w2c = qvec_to_rotmat(qvec)
    return -rot_w2c.T @ tvec


def read_colmap_centers(images_txt: Path) -> dict[str, np.ndarray]:
    centers: dict[str, np.ndarray] = {}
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
        centers[parts[9]] = camera_center_from_w2c(qvec, tvec)
        if idx < len(lines):
            idx += 1
    if not centers:
        raise ValueError(f"No image poses found in {images_txt}")
    return centers


def physical_key_from_name(name: str) -> str:
    parts = Path(name).stem.split("_")
    if len(parts) >= 4 and parts[1] in {"left", "right"}:
        return f"{parts[0]}_{parts[1]}_{parts[-1]}"
    return name


def group_centers_by_physical_frame(centers: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    grouped: dict[str, list[np.ndarray]] = {}
    for name, center in centers.items():
        grouped.setdefault(physical_key_from_name(name), []).append(center)
    return {key: np.stack(values, axis=0).mean(axis=0) for key, values in grouped.items()}


def estimate_sim3(source: np.ndarray, target: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    if source.shape != target.shape or source.shape[1] != 3:
        raise ValueError(f"Expected Nx3 point arrays, got {source.shape} and {target.shape}")
    if source.shape[0] < 3:
        raise ValueError("Need at least 3 corresponding camera centers")

    mu_src = source.mean(axis=0)
    mu_tgt = target.mean(axis=0)
    src_centered = source - mu_src
    tgt_centered = target - mu_tgt
    cov = (tgt_centered.T @ src_centered) / source.shape[0]
    u, singular_values, vt = np.linalg.svd(cov)
    sign = np.eye(3)
    if np.linalg.det(u @ vt) < 0:
        sign[2, 2] = -1
    rot = u @ sign @ vt
    var_src = np.mean(np.sum(src_centered * src_centered, axis=1))
    scale = float(np.trace(np.diag(singular_values) @ sign) / var_src)
    trans = mu_tgt - scale * (rot @ mu_src)
    transformed = scale * (source @ rot.T) + trans
    residuals = np.linalg.norm(transformed - target, axis=1)
    return scale, rot, trans, residuals


def parse_ply_header(path: Path) -> tuple[bytes, int, list[tuple[str, str]], int]:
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
    required = [("x", "float"), ("y", "float"), ("z", "float")]
    for name, type_name in required:
        if not any(prop_name == name and prop_type in ("float", "float32") for prop_name, prop_type in properties):
            raise ValueError(f"PLY must contain float property {name}")
    return bytes(header), vertex_count, properties, header_end


def dtype_from_properties(properties: list[tuple[str, str]]) -> np.dtype:
    fields = []
    for name, type_name in properties:
        if type_name not in PLY_TYPES:
            raise ValueError(f"Unsupported PLY property type: {type_name} {name}")
        fields.append((name, PLY_TYPES[type_name][0]))
    return np.dtype(fields)


def transform_ply(input_ply: Path, output_ply: Path, scale: float, rot: np.ndarray, trans: np.ndarray, chunk_points: int) -> int:
    header, vertex_count, properties, header_end = parse_ply_header(input_ply)
    dtype = dtype_from_properties(properties)
    output_ply.parent.mkdir(parents=True, exist_ok=True)

    with input_ply.open("rb") as src, output_ply.open("wb") as dst:
        src.seek(header_end)
        dst.write(header)
        remaining = vertex_count
        progress = tqdm(total=vertex_count, desc="transform lidar ply", unit="pt")
        while remaining > 0:
            count = min(chunk_points, remaining)
            data = np.fromfile(src, dtype=dtype, count=count)
            xyz = np.stack([data["x"], data["y"], data["z"]], axis=1).astype(np.float64)
            xyz_aligned = scale * (xyz @ rot.T) + trans
            data["x"] = xyz_aligned[:, 0].astype(data["x"].dtype, copy=False)
            data["y"] = xyz_aligned[:, 1].astype(data["y"].dtype, copy=False)
            data["z"] = xyz_aligned[:, 2].astype(data["z"].dtype, copy=False)
            data.tofile(dst)
            remaining -= len(data)
            progress.update(len(data))
        progress.close()
    return vertex_count


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-model", type=Path, required=True, help="COLMAP text model before BA, e.g. sparse_init")
    parser.add_argument("--refined-model", type=Path, required=True, help="COLMAP text model after BA, e.g. reports/sparse_refined_txt")
    parser.add_argument("--input-ply", type=Path, required=True, help="LiDAR PLY in SLAM/init coordinates")
    parser.add_argument("--output-ply", type=Path, required=True, help="Aligned LiDAR PLY in refined COLMAP coordinates")
    parser.add_argument("--report", type=Path, required=True, help="JSON report path")
    parser.add_argument("--chunk-points", type=int, default=1_000_000)
    parser.add_argument("--group-physical-frames", action="store_true", help="Average virtual views belonging to the same physical camera frame before estimating Sim3")
    args = parser.parse_args()

    init_centers = read_colmap_centers(args.init_model / "images.txt")
    refined_centers = read_colmap_centers(args.refined_model / "images.txt")
    raw_init_count = len(init_centers)
    raw_refined_count = len(refined_centers)
    if args.group_physical_frames:
        init_centers = group_centers_by_physical_frame(init_centers)
        refined_centers = group_centers_by_physical_frame(refined_centers)
    names = sorted(set(init_centers) & set(refined_centers))
    source = np.stack([init_centers[name] for name in names], axis=0)
    target = np.stack([refined_centers[name] for name in names], axis=0)
    scale, rot, trans, residuals = estimate_sim3(source, target)
    vertex_count = transform_ply(args.input_ply, args.output_ply, scale, rot, trans, args.chunk_points)

    report = {
        "method": "camera_center_umeyama_sim3",
        "source_model": str(args.init_model),
        "target_model": str(args.refined_model),
        "input_ply": str(args.input_ply),
        "output_ply": str(args.output_ply),
        "group_physical_frames": bool(args.group_physical_frames),
        "raw_init_cameras": raw_init_count,
        "raw_refined_cameras": raw_refined_count,
        "matched_cameras": len(names),
        "transformed_vertices": vertex_count,
        "scale": scale,
        "rotation_matrix": rot.tolist(),
        "translation": trans.tolist(),
        "camera_center_residual_m": {
            "max": float(np.max(residuals)),
            "mean": float(np.mean(residuals)),
            "median": float(np.median(residuals)),
            "p95": float(np.percentile(residuals, 95)),
        },
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
