#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


PLY_TYPE_TO_DTYPE = {
    "char": "i1",
    "uchar": "u1",
    "int8": "i1",
    "uint8": "u1",
    "short": "<i2",
    "ushort": "<u2",
    "int16": "<i2",
    "uint16": "<u2",
    "int": "<i4",
    "uint": "<u4",
    "int32": "<i4",
    "uint32": "<u4",
    "float": "<f4",
    "float32": "<f4",
    "double": "<f8",
    "float64": "<f8",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Transform a Gaussian-splat PLY between two refined COLMAP coordinate systems via LiDAR Sim3 links."
    )
    parser.add_argument("--source-ply", type=Path, required=True, help="Source Gaussian splat PLY to transform")
    parser.add_argument("--output-ply", type=Path, required=True, help="Transformed source splat PLY")
    parser.add_argument("--source-lidar-to-colmap", type=Path, required=True, help="Source lidar_to_refined_colmap_sim3.json")
    parser.add_argument("--target-lidar-to-colmap", type=Path, required=True, help="Target lidar_to_refined_colmap_sim3.json")
    parser.add_argument(
        "--lidar-source-to-target-matrix",
        type=float,
        nargs=16,
        required=True,
        metavar=("M00", "M01", "M02", "M03", "M10", "M11", "M12", "M13", "M20", "M21", "M22", "M23", "M30", "M31", "M32", "M33"),
        help="4x4 matrix mapping source raw LiDAR coordinates to target raw LiDAR coordinates, row-major",
    )
    parser.add_argument("--merge-with", type=Path, help="Optional target-coordinate splat PLY to concatenate after transform")
    parser.add_argument("--merged-output-ply", type=Path, help="Output merged PLY when --merge-with is set")
    parser.add_argument("--report", type=Path, help="Optional JSON report path")
    parser.add_argument("--no-rotate-gaussians", action="store_true", help="Only transform centers/scales, leave rot_* unchanged")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def read_sim3_json(path: Path) -> np.ndarray:
    data = json.loads(path.read_text())
    scale = float(data["scale"])
    rot = np.asarray(data["rotation_matrix"], dtype=np.float64)
    trans = np.asarray(data["translation"], dtype=np.float64)
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = scale * rot
    mat[:3, 3] = trans
    return mat


def read_binary_little_ply(path: Path) -> tuple[bytes, np.ndarray, list[str], int]:
    with path.open("rb") as f:
        header_lines: list[bytes] = []
        vertex_count = None
        properties: list[tuple[str, str]] = []
        in_vertex = False
        while True:
            line = f.readline()
            if not line:
                raise ValueError(f"PLY header ended unexpectedly: {path}")
            header_lines.append(line)
            text = line.decode("ascii", errors="strict").strip()
            if text == "format binary_little_endian 1.0":
                pass
            elif text.startswith("format "):
                raise ValueError(f"Only binary_little_endian PLY is supported: {path}")
            elif text.startswith("element "):
                parts = text.split()
                in_vertex = parts[1] == "vertex"
                if in_vertex:
                    vertex_count = int(parts[2])
            elif in_vertex and text.startswith("property "):
                parts = text.split()
                if len(parts) != 3:
                    raise ValueError(f"List properties are not supported in vertex element: {text}")
                ply_type, name = parts[1], parts[2]
                if ply_type not in PLY_TYPE_TO_DTYPE:
                    raise ValueError(f"Unsupported PLY property type {ply_type!r}: {path}")
                properties.append((name, PLY_TYPE_TO_DTYPE[ply_type]))
            elif text == "end_header":
                break
        if vertex_count is None:
            raise ValueError(f"No vertex element in PLY: {path}")
        dtype = np.dtype(properties)
        payload = f.read(vertex_count * dtype.itemsize)
        if len(payload) != vertex_count * dtype.itemsize:
            raise ValueError(f"PLY payload is truncated: {path}")
        vertices = np.frombuffer(payload, dtype=dtype).copy()
        rest = f.read()
        if rest:
            raise ValueError(f"PLY contains data after vertex payload; only single vertex element is supported: {path}")
    return b"".join(header_lines), vertices, [name for name, _ in properties], vertex_count


def write_binary_little_ply(path: Path, header: bytes, vertices: np.ndarray, force: bool) -> None:
    if path.exists() and not force:
        raise FileExistsError(f"{path} exists; pass --force to overwrite")
    path.parent.mkdir(parents=True, exist_ok=True)

    # Preserve property layout but update vertex count for merged files.
    lines = header.decode("ascii").splitlines()
    new_lines = []
    replaced = False
    for line in lines:
        if line.startswith("element vertex "):
            new_lines.append(f"element vertex {len(vertices)}")
            replaced = True
        else:
            new_lines.append(line)
    if not replaced:
        raise ValueError("Header has no element vertex line")
    out_header = ("\n".join(new_lines) + "\n").encode("ascii")
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as f:
        f.write(out_header)
        f.write(vertices.tobytes())
    tmp.replace(path)


def matrix_similarity_parts(mat: np.ndarray) -> tuple[float, np.ndarray]:
    linear = mat[:3, :3]
    det = float(np.linalg.det(linear))
    if det <= 0:
        raise ValueError(f"Expected positive determinant similarity transform, got det={det}")
    scale = det ** (1.0 / 3.0)
    rot = linear / scale
    u, _, vt = np.linalg.svd(rot)
    rot = u @ vt
    if np.linalg.det(rot) < 0:
        u[:, -1] *= -1
        rot = u @ vt
    return scale, rot


def quat_wxyz_to_matrix(q: np.ndarray) -> np.ndarray:
    q = q.astype(np.float64, copy=False)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    out = np.empty((len(q), 3, 3), dtype=np.float64)
    out[:, 0, 0] = 1 - 2 * (y * y + z * z)
    out[:, 0, 1] = 2 * (x * y - w * z)
    out[:, 0, 2] = 2 * (x * z + w * y)
    out[:, 1, 0] = 2 * (x * y + w * z)
    out[:, 1, 1] = 1 - 2 * (x * x + z * z)
    out[:, 1, 2] = 2 * (y * z - w * x)
    out[:, 2, 0] = 2 * (x * z - w * y)
    out[:, 2, 1] = 2 * (y * z + w * x)
    out[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return out


def matrix_to_quat_wxyz(rot: np.ndarray) -> np.ndarray:
    q = np.empty((len(rot), 4), dtype=np.float64)
    tr = rot[:, 0, 0] + rot[:, 1, 1] + rot[:, 2, 2]
    pos = tr > 0
    s = np.sqrt(np.maximum(tr[pos] + 1.0, 0.0)) * 2.0
    q[pos, 0] = 0.25 * s
    q[pos, 1] = (rot[pos, 2, 1] - rot[pos, 1, 2]) / s
    q[pos, 2] = (rot[pos, 0, 2] - rot[pos, 2, 0]) / s
    q[pos, 3] = (rot[pos, 1, 0] - rot[pos, 0, 1]) / s

    for idx in np.where(~pos)[0]:
        r = rot[idx]
        if r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
            s = math.sqrt(max(1.0 + r[0, 0] - r[1, 1] - r[2, 2], 0.0)) * 2.0
            q[idx] = [(r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s]
        elif r[1, 1] > r[2, 2]:
            s = math.sqrt(max(1.0 + r[1, 1] - r[0, 0] - r[2, 2], 0.0)) * 2.0
            q[idx] = [(r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s]
        else:
            s = math.sqrt(max(1.0 + r[2, 2] - r[0, 0] - r[1, 1], 0.0)) * 2.0
            q[idx] = [(r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s]
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    return q


def transform_vertices(vertices: np.ndarray, mat: np.ndarray, rotate_gaussians: bool) -> np.ndarray:
    out = vertices.copy()
    scale, rot = matrix_similarity_parts(mat)
    xyz = np.stack([out["x"], out["y"], out["z"]], axis=1).astype(np.float64)
    xyz_new = xyz @ mat[:3, :3].T + mat[:3, 3]
    out["x"], out["y"], out["z"] = xyz_new[:, 0], xyz_new[:, 1], xyz_new[:, 2]

    for names in (("nx", "ny", "nz"),):
        if all(name in out.dtype.names for name in names):
            normals = np.stack([out[names[0]], out[names[1]], out[names[2]]], axis=1).astype(np.float64)
            n_new = normals @ rot.T
            out[names[0]], out[names[1]], out[names[2]] = n_new[:, 0], n_new[:, 1], n_new[:, 2]

    scale_names = sorted([name for name in out.dtype.names if name.startswith("scale_")], key=lambda v: int(v.split("_")[-1]))
    if scale_names:
        log_scale = math.log(scale)
        for name in scale_names:
            out[name] = out[name] + log_scale

    rot_names = sorted([name for name in out.dtype.names if name.startswith("rot_")], key=lambda v: int(v.split("_")[-1]))
    if rotate_gaussians and len(rot_names) == 4:
        q = np.stack([out[name] for name in rot_names], axis=1)
        old_rot = quat_wxyz_to_matrix(q)
        new_rot = np.einsum("ij,njk->nik", rot, old_rot)
        q_new = matrix_to_quat_wxyz(new_rot)
        for idx, name in enumerate(rot_names):
            out[name] = q_new[:, idx]
    return out


def main() -> None:
    args = parse_args()
    if args.merge_with and not args.merged_output_ply:
        raise SystemExit("--merged-output-ply is required when --merge-with is set")

    source_lidar_to_colmap = read_sim3_json(args.source_lidar_to_colmap)
    target_lidar_to_colmap = read_sim3_json(args.target_lidar_to_colmap)
    lidar_source_to_target = np.asarray(args.lidar_source_to_target_matrix, dtype=np.float64).reshape(4, 4)
    source_colmap_to_target_colmap = target_lidar_to_colmap @ lidar_source_to_target @ np.linalg.inv(source_lidar_to_colmap)
    scale, rot = matrix_similarity_parts(source_colmap_to_target_colmap)

    header, vertices, properties, _ = read_binary_little_ply(args.source_ply)
    transformed = transform_vertices(vertices, source_colmap_to_target_colmap, not args.no_rotate_gaussians)
    write_binary_little_ply(args.output_ply, header, transformed, args.force)

    merged_count = None
    if args.merge_with:
        merge_header, merge_vertices, merge_properties, _ = read_binary_little_ply(args.merge_with)
        if merge_properties != properties:
            raise ValueError("Cannot merge PLYs with different vertex property layouts")
        merged = np.concatenate([merge_vertices, transformed])
        write_binary_little_ply(args.merged_output_ply, merge_header, merged, args.force)
        merged_count = int(len(merged))

    report = {
        "source_ply": str(args.source_ply),
        "output_ply": str(args.output_ply),
        "merge_with": str(args.merge_with) if args.merge_with else None,
        "merged_output_ply": str(args.merged_output_ply) if args.merged_output_ply else None,
        "source_vertices": int(len(vertices)),
        "merged_vertices": merged_count,
        "source_lidar_to_colmap": str(args.source_lidar_to_colmap),
        "target_lidar_to_colmap": str(args.target_lidar_to_colmap),
        "lidar_source_to_target_matrix": lidar_source_to_target.tolist(),
        "source_colmap_to_target_colmap_matrix": source_colmap_to_target_colmap.tolist(),
        "source_colmap_to_target_colmap_scale": scale,
        "source_colmap_to_target_colmap_rotation": rot.tolist(),
    }
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
