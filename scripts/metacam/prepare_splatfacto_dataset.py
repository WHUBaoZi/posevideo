#!/usr/bin/env python3
"""Prepare a Nerfstudio Splatfacto dataset from a MetaCam COLMAP dataset."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np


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


def colmap_to_ns_c2w(qvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    rot = qvec_to_rotmat(qvec)
    center = -rot.T @ tvec
    colmap_to_opengl = np.diag([1.0, -1.0, -1.0])
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, :3] = rot.T @ colmap_to_opengl
    c2w[:3, 3] = center
    return c2w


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
            raise ValueError(f"Unsupported COLMAP camera model: {model}")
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
                "c2w": colmap_to_ns_c2w(qvec, tvec),
            }
        )
        if idx < len(lines):
            idx += 1
    if not images:
        raise ValueError(f"No images found in {path}")
    return sorted(images, key=lambda item: item["name"])


def ensure_text_model(colmap_dataset: Path, model_txt: Path, colmap_bin: str, force: bool) -> None:
    if force and model_txt.exists():
        shutil.rmtree(model_txt)
    if (model_txt / "cameras.txt").exists() and (model_txt / "images.txt").exists():
        return
    existing_txt = colmap_dataset / "reports" / "sparse_refined_txt"
    if (existing_txt / "cameras.txt").exists() and (existing_txt / "images.txt").exists():
        model_txt.mkdir(parents=True, exist_ok=True)
        for name in ("cameras.txt", "images.txt", "points3D.txt"):
            src = existing_txt / name
            if src.exists():
                shutil.copy2(src, model_txt / name)
        return
    model_txt.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            colmap_bin,
            "model_converter",
            "--input_path",
            str(colmap_dataset / "sparse" / "0"),
            "--output_path",
            str(model_txt),
            "--output_type",
            "TXT",
        ],
        check=True,
    )


def export_sparse_ply(colmap_dataset: Path, output_ply: Path, colmap_bin: str, force: bool) -> Path | None:
    if output_ply.exists() and not force:
        return output_ply
    output_ply.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run(
            [
                colmap_bin,
                "model_converter",
                "--input_path",
                str(colmap_dataset / "sparse" / "0"),
                "--output_path",
                str(output_ply),
                "--output_type",
                "PLY",
            ],
            check=True,
        )
        return output_ply
    except subprocess.CalledProcessError:
        if output_ply.exists():
            output_ply.unlink()
        return None


def make_transforms(cameras: dict[int, dict[str, Any]], images: list[dict[str, Any]], ply_path: Path | None) -> dict[str, Any]:
    frames: list[dict[str, Any]] = []
    for image in images:
        camera = cameras[image["camera_id"]]
        frames.append(
            {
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
        )

    first_camera = cameras[images[0]["camera_id"]]
    transforms: dict[str, Any] = {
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
        "frames": frames,
    }
    if ply_path is not None:
        transforms["ply_file_path"] = ply_path.name
    return transforms


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--colmap-dataset", type=Path, required=True)
    parser.add_argument("--colmap-bin", default="colmap")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    dataset = args.colmap_dataset.resolve()
    sparse = dataset / "sparse" / "0"
    if not (dataset / "images").is_dir() or not sparse.is_dir():
        raise SystemExit(f"Not a COLMAP dataset: {dataset}")

    model_txt = dataset / "reports" / "splatfacto_sparse_txt"
    ensure_text_model(dataset, model_txt, args.colmap_bin, args.force)
    cameras = read_cameras_txt(model_txt / "cameras.txt")
    images = read_images_txt(model_txt / "images.txt")

    sparse_ply = export_sparse_ply(dataset, dataset / "sparse_points_for_splatfacto.ply", args.colmap_bin, args.force)
    if sparse_ply is None and (dataset / "lidar_init_for_3dgs.ply").exists():
        sparse_ply = dataset / "lidar_init_for_3dgs.ply"

    transforms = make_transforms(cameras, images, sparse_ply)
    (dataset / "transforms.json").write_text(json.dumps(transforms, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report = {
        "colmap_dataset": str(dataset),
        "frames": len(images),
        "cameras": len(cameras),
        "transforms": str(dataset / "transforms.json"),
        "ply_file_path": transforms.get("ply_file_path"),
    }
    report_path = dataset / "reports" / "splatfacto_prepare_summary.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
