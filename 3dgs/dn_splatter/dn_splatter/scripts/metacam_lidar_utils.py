"""Utilities for Metacam LiDAR projection validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)


def frame_intrinsics(meta: dict[str, Any], frame: dict[str, Any]) -> dict[str, float]:
    return {
        "fx": float(frame.get("fl_x", meta["fl_x"])),
        "fy": float(frame.get("fl_y", meta["fl_y"])),
        "cx": float(frame.get("cx", meta["cx"])),
        "cy": float(frame.get("cy", meta["cy"])),
        "w": int(frame.get("w", meta["w"])),
        "h": int(frame.get("h", meta["h"])),
        "k1": float(frame.get("k1", meta.get("k1", 0.0)) or 0.0),
        "k2": float(frame.get("k2", meta.get("k2", 0.0)) or 0.0),
        "k3": float(frame.get("k3", meta.get("k3", 0.0)) or 0.0),
        "p1": float(frame.get("p1", meta.get("p1", 0.0)) or 0.0),
        "p2": float(frame.get("p2", meta.get("p2", 0.0)) or 0.0),
    }


def frame_c2w(frame: dict[str, Any]) -> np.ndarray:
    c2w = np.asarray(frame["transform_matrix"], dtype=np.float64)
    if c2w.shape == (3, 4):
        c2w = np.vstack([c2w, np.array([0.0, 0.0, 0.0, 1.0])])
    if c2w.shape != (4, 4):
        raise ValueError(f"Expected 3x4 or 4x4 transform_matrix, got {c2w.shape}")
    return c2w


def apply_transform(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    hom = np.concatenate([points, np.ones((len(points), 1), dtype=points.dtype)], axis=1)
    return (hom @ matrix.T)[:, :3]


def transform_point_cloud(pcd: o3d.geometry.PointCloud, matrix: np.ndarray) -> o3d.geometry.PointCloud:
    out = o3d.geometry.PointCloud(pcd)
    out.points = o3d.utility.Vector3dVector(apply_transform(np.asarray(out.points), matrix))
    return out


def project_points_opengl(
    points_world: np.ndarray,
    c2w: np.ndarray,
    intr: dict[str, float],
    min_depth: float = 0.05,
    max_depth: float = 30.0,
    chunk_size: int = 250_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project world points using Nerfstudio/OpenGL c2w convention.

    Camera forward is -Z, so returned depth is camera-frame -z.
    """

    w2c = np.linalg.inv(c2w)
    us: list[np.ndarray] = []
    vs: list[np.ndarray] = []
    ds: list[np.ndarray] = []
    idxs: list[np.ndarray] = []
    width = int(intr["w"])
    height = int(intr["h"])
    fx = intr["fx"]
    fy = intr["fy"]
    cx = intr["cx"]
    cy = intr["cy"]
    k1 = intr.get("k1", 0.0)
    k2 = intr.get("k2", 0.0)
    k3 = intr.get("k3", 0.0)
    p1 = intr.get("p1", 0.0)
    p2 = intr.get("p2", 0.0)

    for start in range(0, len(points_world), chunk_size):
        stop = min(start + chunk_size, len(points_world))
        pts = points_world[start:stop]
        hom = np.concatenate([pts, np.ones((len(pts), 1), dtype=pts.dtype)], axis=1)
        cam = (hom @ w2c.T)[:, :3]
        depth = -cam[:, 2]
        valid_depth = (depth > min_depth) & (depth < max_depth) & np.isfinite(depth)
        if not np.any(valid_depth):
            continue

        x = cam[:, 0] / depth
        y = cam[:, 1] / depth
        r2 = x * x + y * y
        radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
        x_dist = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
        y_dist = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
        u = fx * x_dist + cx
        v = fy * y_dist + cy
        valid = (
            valid_depth
            & np.isfinite(u)
            & np.isfinite(v)
            & (u >= 0)
            & (u < width)
            & (v >= 0)
            & (v < height)
        )
        if not np.any(valid):
            continue
        us.append(u[valid])
        vs.append(v[valid])
        ds.append(depth[valid])
        idxs.append(np.nonzero(valid)[0] + start)

    if not us:
        empty_float = np.empty((0,), dtype=np.float32)
        empty_int = np.empty((0,), dtype=np.int64)
        return empty_float, empty_float, empty_float, empty_int
    return (
        np.concatenate(us).astype(np.float32),
        np.concatenate(vs).astype(np.float32),
        np.concatenate(ds).astype(np.float32),
        np.concatenate(idxs).astype(np.int64),
    )


def zbuffer_depth(
    u: np.ndarray,
    v: np.ndarray,
    depth: np.ndarray,
    height: int,
    width: int,
) -> tuple[np.ndarray, int]:
    depth_map = np.zeros((height, width), dtype=np.float32)
    collisions = 0
    if len(depth) == 0:
        return depth_map, collisions

    ui = np.floor(u).astype(np.int64)
    vi = np.floor(v).astype(np.int64)
    order = np.argsort(depth)
    filled = np.zeros((height, width), dtype=bool)
    for idx in order:
        x = ui[idx]
        y = vi[idx]
        if filled[y, x]:
            collisions += 1
            continue
        depth_map[y, x] = depth[idx]
        filled[y, x] = True
    return depth_map, collisions


def splat_depth(depth_map: np.ndarray, radius: int = 1) -> np.ndarray:
    if radius <= 0:
        return depth_map.copy()
    height, width = depth_map.shape
    out = depth_map.copy()
    ys, xs = np.nonzero(depth_map > 0)
    vals = depth_map[ys, xs]
    order = np.argsort(vals)
    for idx in order:
        x = int(xs[idx])
        y = int(ys[idx])
        value = float(vals[idx])
        y0 = max(0, y - radius)
        y1 = min(height, y + radius + 1)
        x0 = max(0, x - radius)
        x1 = min(width, x + radius + 1)
        patch = out[y0:y1, x0:x1]
        mask = (patch == 0) | (value < patch)
        patch[mask] = value
    return out


def summarize_depth(depth_map: np.ndarray) -> dict[str, Any]:
    nonzero = depth_map[depth_map > 0]
    total = int(depth_map.size)
    if len(nonzero) == 0:
        return {
            "nonzero_pixels": 0,
            "nonzero_ratio": 0.0,
            "min_depth": None,
            "median_depth": None,
            "max_depth": None,
        }
    return {
        "nonzero_pixels": int(len(nonzero)),
        "nonzero_ratio": float(len(nonzero) / total),
        "min_depth": float(np.min(nonzero)),
        "median_depth": float(np.median(nonzero)),
        "max_depth": float(np.max(nonzero)),
    }


def write_point_cloud(path: Path, points: np.ndarray, colors: np.ndarray | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    if colors is not None:
        colors = np.clip(colors, 0.0, 1.0)
        pcd.colors = o3d.utility.Vector3dVector(colors.astype(np.float64))
    o3d.io.write_point_cloud(str(path), pcd, write_ascii=True)
