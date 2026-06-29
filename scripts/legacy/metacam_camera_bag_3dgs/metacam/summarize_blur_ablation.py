#!/usr/bin/env python3
"""Summarize MetaCam blur ablation COLMAP and FastGS outputs."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path
from typing import Any


EXPERIMENTS = [
    ("E0_baseline_3v90_slam", "center,left,right", 90, "auto", "slam_ba"),
    ("E1_3v90_mapper", "center,left,right", 90, "auto", "visual_mapper"),
    ("E2_center90_slam", "center", 90, "auto", "slam_ba"),
    ("E3_center75_slam", "center", 75, "1280", "slam_ba"),
    ("E4_3v75_slam", "center,left,right", 75, "1280", "slam_ba"),
    ("E5_center75_mapper", "center", 75, "1280", "visual_mapper"),
    ("E6_3v90_slam_refine_intrinsics", "center,left,right", 90, "auto", "slam_ba_refine_intrinsics"),
]


def read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text())


def parse_model_analyzer(colmap_bin: str, sparse_dir: Path) -> dict[str, Any]:
    if not sparse_dir.exists():
        return {"exists": False}
    proc = subprocess.run(
        [colmap_bin, "model_analyzer", "--path", str(sparse_dir)],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    text = proc.stdout

    def find_int(label: str) -> int | None:
        match = re.search(rf"^{re.escape(label)}:\s+([0-9]+)", text, re.MULTILINE)
        return int(match.group(1)) if match else None

    def find_float(label: str) -> float | None:
        match = re.search(rf"^{re.escape(label)}:\s+([0-9.]+)", text, re.MULTILINE)
        return float(match.group(1)) if match else None

    return {
        "exists": True,
        "returncode": proc.returncode,
        "cameras": find_int("Cameras"),
        "images": find_int("Images"),
        "registered_images": find_int("Registered images"),
        "points": find_int("Points"),
        "observations": find_int("Observations"),
        "mean_reprojection_error_px": find_float("Mean reprojection error"),
    }


def manifest_summary(path: Path) -> dict[str, Any] | None:
    data = read_json(path)
    if data is None:
        return None
    images = data.get("images", [])
    return {
        "source_image_size": data.get("source_image_size"),
        "virtual_camera": {
            "width": data.get("virtual_camera", {}).get("width"),
            "height": data.get("virtual_camera", {}).get("height"),
            "params": data.get("virtual_camera", {}).get("params"),
        },
        "prepared_images": len(images),
        "slots": len({item.get("slot") for item in images}),
        "by_side": {side: sum(item.get("side") == side for item in images) for side in sorted({item.get("side") for item in images})},
        "by_view": {view: sum(item.get("view") == view for item in images) for view in sorted({item.get("view") for item in images})},
        "sample_fps": data.get("sample_fps"),
    }


def fastgs_colmap_sparse_summary(path: Path) -> dict[str, Any] | None:
    data = read_json(path)
    if data is None:
        return None
    for run in data.get("runs", []):
        if run.get("name") == "colmap_sparse":
            return run
    return None


def short_metric(data: dict[str, Any] | None, *keys: str) -> Any:
    cur: Any = data
    for key in keys:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(key)
    return cur


def write_markdown(summary: list[dict[str, Any]], path: Path) -> None:
    lines = [
        "# MetaCam Blur Ablation Summary",
        "",
        "| Experiment | Views | FOV | Mode | Images | Points | Reproj px | Pose mean m | Pose mean deg | LiDAR residual mean m | Gaussians | PLY |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for item in summary:
        colmap = item.get("colmap_model") or {}
        pose = item.get("pose_delta_after_ba") or {}
        lidar = item.get("lidar_to_refined_colmap_sim3") or {}
        fastgs = item.get("fastgs_colmap_sparse") or {}
        lines.append(
            "| {name} | {views} | {fov} | {mode} | {images} | {points} | {err} | {pm} | {pd} | {lr} | {g} | {ply} |".format(
                name=item["name"],
                views=item["views"],
                fov=item["view_fov"],
                mode=item["recon_mode"],
                images=colmap.get("registered_images"),
                points=colmap.get("points"),
                err=colmap.get("mean_reprojection_error_px"),
                pm=short_metric(pose, "translation_delta_m", "mean"),
                pd=short_metric(pose, "rotation_delta_deg", "mean"),
                lr=short_metric(lidar, "camera_center_residual_m", "mean"),
                g=fastgs.get("gaussian_vertices"),
                ply=fastgs.get("export_ply"),
            )
        )
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--experiment-root", type=Path)
    parser.add_argument("--colmap-bin", default="colmap")
    args = parser.parse_args()

    dataset_dir = args.dataset_dir.resolve()
    experiment_root = (args.experiment_root or dataset_dir / "outputs/3dgs/blur_ablation_fov_view_mapper").resolve()
    colmap_root = experiment_root / "colmap"
    fastgs_root = experiment_root / "fastgs"

    summary: list[dict[str, Any]] = []
    for name, views, view_fov, output_size, recon_mode in EXPERIMENTS:
        colmap_dir = colmap_root / name
        fastgs_dir = fastgs_root / name
        item = {
            "name": name,
            "views": views,
            "view_fov": view_fov,
            "output_size": output_size,
            "recon_mode": recon_mode,
            "colmap_dir": str(colmap_dir),
            "fastgs_dir": str(fastgs_dir),
            "manifest": manifest_summary(colmap_dir / "manifest.json"),
            "colmap_model": parse_model_analyzer(args.colmap_bin, colmap_dir / "sparse/0"),
            "pose_alignment_summary": read_json(colmap_dir / "reports/pose_alignment_summary.json"),
            "pose_delta_after_ba": read_json(colmap_dir / "reports/pose_delta_after_ba.json"),
            "lidar_to_refined_colmap_sim3": read_json(colmap_dir / "reports/lidar_to_refined_colmap_sim3.json"),
            "fastgs_colmap_sparse": fastgs_colmap_sparse_summary(fastgs_dir / "reports/fastgs_summary.json"),
            "diagnostics": {
                "colmap_reprojection_dir": str(experiment_root / "diagnostics/colmap_reprojection" / name),
                "fastgs_train_render_compare_dir": str(experiment_root / "diagnostics/fastgs_train_render_compare" / name),
            },
        }
        summary.append(item)

    experiment_root.mkdir(parents=True, exist_ok=True)
    json_path = experiment_root / "ablation_summary.json"
    md_path = experiment_root / "ablation_summary.md"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    write_markdown(summary, md_path)
    print(f"Wrote {json_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
