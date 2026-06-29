"""Create an Area6a LiDAR geometry validation dataset."""

from __future__ import annotations

import argparse
import shutil
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import numpy as np
import open3d as o3d

from dn_splatter.scripts.metacam_lidar_utils import (
    apply_transform,
    frame_c2w,
    frame_intrinsics,
    load_json,
    project_points_opengl,
    save_json,
    splat_depth,
    summarize_depth,
    write_point_cloud,
    zbuffer_depth,
)


METACAM_ROOT = Path("/home/baobaozi/metacam")
DEFAULT_SOURCE_DATASET = (
    METACAM_ROOT
    / "outputs/area6a/runs/20260509_104932_pure_vision_seq_exhaustive/dataset"
)
DEFAULT_RAW_LIDAR = METACAM_ROOT / "outputs/area6a/inputs/lidar/area6a_lidar.ply"
DEFAULT_TRANSFORM = METACAM_ROOT / "outputs/area6a/inputs/lidar/lidar_to_sparse.json"
DEFAULT_OUTPUT_ROOT = METACAM_ROOT / "outputs/area6a/runs"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dataset", type=Path, default=DEFAULT_SOURCE_DATASET)
    parser.add_argument("--raw-lidar", type=Path, default=DEFAULT_RAW_LIDAR)
    parser.add_argument("--transform-json", type=Path, default=DEFAULT_TRANSFORM)
    parser.add_argument("--run-root", type=Path, default=None)
    parser.add_argument("--voxel-size", type=float, default=0.03)
    parser.add_argument("--splat-radius", type=int, default=1)
    parser.add_argument("--min-depth", type=float, default=0.05)
    parser.add_argument("--max-depth", type=float, default=30.0)
    parser.add_argument("--overlay-count", type=int, default=8)
    parser.add_argument("--visibility-tolerance", type=float, default=0.08)
    return parser.parse_args()


def copy_dataset(source: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=False)
    for name in ["images", "mono_depth", "normals_from_pretrain"]:
        src = source / name
        if not src.exists():
            raise FileNotFoundError(src)
        shutil.copytree(src, target / name, copy_function=shutil.copy2)
    shutil.copy2(source / "transforms.json", target / "transforms.json")


def make_run_root(run_root: Path | None) -> Path:
    if run_root is not None:
        return run_root
    timestamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S")
    return DEFAULT_OUTPUT_ROOT / f"{timestamp}_lidar_geometry_validation"


def voxel_downsample(points: np.ndarray, colors: np.ndarray, voxel_size: float) -> tuple[np.ndarray, np.ndarray]:
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    pcd.colors = o3d.utility.Vector3dVector(np.clip(colors, 0.0, 1.0).astype(np.float64))
    pcd = pcd.voxel_down_sample(voxel_size=voxel_size)
    return np.asarray(pcd.points), np.asarray(pcd.colors)


def color_seed_from_images(
    seed_points: np.ndarray,
    meta: dict,
    dataset_root: Path,
    zbuffer_maps: dict[str, np.ndarray],
    visibility_tolerance: float,
) -> tuple[np.ndarray, dict]:
    color_samples: list[list[np.ndarray]] = [[] for _ in range(len(seed_points))]
    stats = {
        "seed_points": int(len(seed_points)),
        "views": [],
    }
    for frame in meta["frames"]:
        intr = frame_intrinsics(meta, frame)
        c2w = frame_c2w(frame)
        u, v, depth, idx = project_points_opengl(seed_points, c2w, intr)
        image_path = dataset_root / frame["file_path"]
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(image_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        zbuf = zbuffer_maps[Path(frame["file_path"]).stem]
        ui = np.floor(u).astype(np.int64)
        vi = np.floor(v).astype(np.int64)
        visible = np.abs(zbuf[vi, ui] - depth) <= visibility_tolerance
        visible_idx = idx[visible]
        for point_index, x, y in zip(visible_idx, ui[visible], vi[visible]):
            color_samples[int(point_index)].append(image[int(y), int(x)])
        stats["views"].append(
            {
                "image": frame["file_path"],
                "projected_seed_points": int(len(idx)),
                "visible_seed_points": int(np.count_nonzero(visible)),
            }
        )

    colors = np.full((len(seed_points), 3), 0.5, dtype=np.float32)
    colored = 0
    for i, samples in enumerate(color_samples):
        if samples:
            colors[i] = np.median(np.stack(samples, axis=0), axis=0)
            colored += 1
    stats["colored_seed_points"] = int(colored)
    stats["fallback_color_points"] = int(len(seed_points) - colored)
    return colors, stats


def write_overlay(path: Path, image: np.ndarray, u: np.ndarray, v: np.ndarray, depth: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    overlay = image.copy()
    if len(depth) > 0:
        dmin = float(np.percentile(depth, 5))
        dmax = float(np.percentile(depth, 95))
        denom = max(dmax - dmin, 1e-6)
        norm = np.clip((depth - dmin) / denom, 0.0, 1.0)
        colors = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO).reshape(-1, 3)
        for x, y, color in zip(np.floor(u).astype(int), np.floor(v).astype(int), colors):
            cv2.circle(overlay, (int(x), int(y)), 1, tuple(int(c) for c in color), -1)
    cv2.imwrite(str(path), overlay)


def main() -> None:
    args = parse_args()
    run_root = make_run_root(args.run_root)
    dataset_root = run_root / "dataset"
    lidar_dir = run_root / "lidar"
    logs_dir = run_root / "logs"
    debug_dir = run_root / "debug"
    for path in [run_root, lidar_dir, logs_dir, debug_dir]:
        path.mkdir(parents=True, exist_ok=True)

    copy_dataset(args.source_dataset, dataset_root)
    meta_path = dataset_root / "transforms.json"
    meta = load_json(meta_path)

    transform_info = load_json(args.transform_json)
    lidar_to_sparse = np.asarray(transform_info["matrix_4x4"], dtype=np.float64)
    raw_pcd = o3d.io.read_point_cloud(str(args.raw_lidar))
    if raw_pcd.is_empty():
        raise RuntimeError(f"LiDAR point cloud is empty: {args.raw_lidar}")
    raw_points = np.asarray(raw_pcd.points)
    raw_colors = np.asarray(raw_pcd.colors) if raw_pcd.has_colors() else np.full((len(raw_points), 3), 0.5)
    lidar_points = apply_transform(raw_points, lidar_to_sparse)
    write_point_cloud(lidar_dir / "lidar_in_sparse.ply", lidar_points, raw_colors)

    zbuffer_dir = dataset_root / "sfm_depths_zbuffer"
    splat_dir = dataset_root / f"sfm_depths_splat_r{args.splat_radius}"
    zbuffer_dir.mkdir(parents=True, exist_ok=True)
    splat_dir.mkdir(parents=True, exist_ok=True)

    projection_frames = []
    zbuffer_maps: dict[str, np.ndarray] = {}
    visible_mask = np.zeros(len(lidar_points), dtype=bool)
    overlay_indices = set(np.linspace(0, len(meta["frames"]) - 1, min(args.overlay_count, len(meta["frames"])), dtype=int))

    for frame_index, frame in enumerate(meta["frames"]):
        intr = frame_intrinsics(meta, frame)
        stem = Path(frame["file_path"]).stem
        u, v, depth, point_idx = project_points_opengl(
            lidar_points,
            frame_c2w(frame),
            intr,
            min_depth=args.min_depth,
            max_depth=args.max_depth,
        )
        visible_mask[point_idx] = True
        zbuffer, collisions = zbuffer_depth(u, v, depth, int(intr["h"]), int(intr["w"]))
        splat = splat_depth(zbuffer, radius=args.splat_radius)
        np.save(zbuffer_dir / f"{stem}.npy", zbuffer)
        np.save(splat_dir / f"{stem}.npy", splat)
        zbuffer_maps[stem] = zbuffer

        frame_summary = {
            "frame_index": frame_index,
            "image": frame["file_path"],
            "stem": stem,
            "projected_points": int(len(depth)),
            "zbuffer_collisions": int(collisions),
            "zbuffer": summarize_depth(zbuffer),
            "splat": summarize_depth(splat),
        }
        projection_frames.append(frame_summary)

        if frame_index in overlay_indices:
            image = cv2.imread(str(dataset_root / frame["file_path"]), cv2.IMREAD_COLOR)
            if image is not None:
                write_overlay(debug_dir / f"overlay_{frame_index:03d}_{stem}.jpg", image, u, v, depth)

    visible_points = lidar_points[visible_mask]
    visible_colors = raw_colors[visible_mask]
    seed_points, seed_colors_initial = voxel_downsample(visible_points, visible_colors, args.voxel_size)
    seed_colors, color_stats = color_seed_from_images(
        seed_points,
        meta,
        dataset_root,
        zbuffer_maps,
        visibility_tolerance=args.visibility_tolerance,
    )
    write_point_cloud(dataset_root / "lidar_seed.ply", seed_points, seed_colors)
    meta["ply_file_path"] = "lidar_seed.ply"
    save_json(meta_path, meta)

    summary = {
        "run_root": str(run_root),
        "source_dataset": str(args.source_dataset),
        "raw_lidar": str(args.raw_lidar),
        "transform_json": str(args.transform_json),
        "coordinate_convention": "Nerfstudio/OpenGL c2w; camera forward is -Z; depth is -camera_z",
        "input_lidar_points": int(len(raw_points)),
        "visible_lidar_points": int(np.count_nonzero(visible_mask)),
        "voxel_size": args.voxel_size,
        "seed_points": int(len(seed_points)),
        "seed_initial_color_points": int(len(seed_colors_initial)),
        "splat_radius": args.splat_radius,
        "min_depth": args.min_depth,
        "max_depth": args.max_depth,
        "frames": projection_frames,
        "coloring": color_stats,
    }
    save_json(logs_dir / "projection_summary.json", summary)

    manifest = {
        "region": "area6a",
        "run_type": "lidar_geometry_validation",
        "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "run_root": str(run_root),
        "dataset": str(dataset_root),
        "outputs": {
            "lidar_in_sparse": str(lidar_dir / "lidar_in_sparse.ply"),
            "lidar_seed": str(dataset_root / "lidar_seed.ply"),
            "sfm_depths_zbuffer": str(zbuffer_dir),
            "sfm_depths_splat": str(splat_dir),
            "projection_summary": str(logs_dir / "projection_summary.json"),
            "debug_overlays": str(debug_dir),
        },
    }
    save_json(run_root / "manifest.json", manifest)
    (run_root / "README.md").write_text(
        "# Area6a LiDAR Geometry Validation\n\n"
        "This run validates LiDAR projection, seed generation, and depth coverage only. "
        "It does not contain DN-Splatter training outputs.\n",
        encoding="utf-8",
    )
    print(run_root)


if __name__ == "__main__":
    main()
