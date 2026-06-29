#!/usr/bin/env python3
"""Build a standard COLMAP 3DGS dataset with LiDAR points as initialization."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from build_lidar_init_dnsplatter_dataset import (
    convert_model_to_text,
    copy_model_with_lidar_points,
    crop_points,
    hardlink_or_copy_tree,
    read_colmap_centers,
    read_lidar_ply,
    voxel_downsample,
    choose_voxel_size,
    write_binary_ply,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--colmap-dataset", type=Path, required=True, help="Refined COLMAP dataset root containing images/ and sparse/0/")
    parser.add_argument("--aligned-lidar-ply", type=Path, required=True, help="LiDAR PLY already aligned to refined COLMAP coordinates")
    parser.add_argument("--output", type=Path, required=True, help="Output 3DGS dataset directory")
    parser.add_argument("--target-points", type=int, default=500_000, help="Target LiDAR initialization point count")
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
    if not args.aligned_lidar_ply.is_file():
        raise SystemExit(f"Missing aligned LiDAR PLY: {args.aligned_lidar_ply}")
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
    voxel_size, estimated_count = choose_voxel_size(xyz_crop, args.target_points)
    xyz_down, rgb_down = voxel_downsample(xyz_crop, rgb_crop, voxel_size)
    del xyz_crop, rgb_crop

    print("Step 6/6: writing standard 3DGS COLMAP dataset")
    write_binary_ply(args.output / "lidar_seed.ply", xyz_down, rgb_down)
    copy_model_with_lidar_points(source_model, args.output / "sparse" / "0", xyz_down, rgb_down)

    report = {
        "source_colmap_dataset": str(args.colmap_dataset),
        "aligned_lidar_ply": str(args.aligned_lidar_ply),
        "output": str(args.output),
        "registered_images": registered_images,
        "target_points": int(args.target_points),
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
