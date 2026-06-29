#!/usr/bin/env python3
"""Build a COLMAP pose-prior text model from a phone ARCore pose dataset."""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np


CAMERA_MODEL_IDS = {
    "SIMPLE_PINHOLE": 0,
    "PINHOLE": 1,
    "SIMPLE_RADIAL": 2,
    "RADIAL": 3,
    "OPENCV": 4,
    "OPENCV_FISHEYE": 5,
    "FULL_OPENCV": 6,
}


def qvec_from_rotmat(rot: np.ndarray) -> np.ndarray:
    m = rot.astype(np.float64)
    trace = float(np.trace(m))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (m[2, 1] - m[1, 2]) / s
        qy = (m[0, 2] - m[2, 0]) / s
        qz = (m[1, 0] - m[0, 1]) / s
    else:
        idx = int(np.argmax(np.diag(m)))
        if idx == 0:
            s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
            qw = (m[2, 1] - m[1, 2]) / s
            qx = 0.25 * s
            qy = (m[0, 1] + m[1, 0]) / s
            qz = (m[0, 2] + m[2, 0]) / s
        elif idx == 1:
            s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
            qw = (m[0, 2] - m[2, 0]) / s
            qx = (m[0, 1] + m[1, 0]) / s
            qy = 0.25 * s
            qz = (m[1, 2] + m[2, 1]) / s
        else:
            s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
            qw = (m[1, 0] - m[0, 1]) / s
            qx = (m[0, 2] + m[2, 0]) / s
            qy = (m[1, 2] + m[2, 1]) / s
            qz = 0.25 * s
    qvec = np.array([qw, qx, qy, qz], dtype=np.float64)
    qvec /= np.linalg.norm(qvec)
    if qvec[0] < 0:
        qvec *= -1.0
    return qvec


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


def ns_c2w_to_colmap_w2c(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    opengl_to_colmap = np.diag([1.0, -1.0, -1.0])
    rot_c2w_colmap = matrix[:3, :3] @ opengl_to_colmap
    rot_w2c = rot_c2w_colmap.T
    center = matrix[:3, 3]
    tvec = -rot_w2c @ center
    return qvec_from_rotmat(rot_w2c), tvec


def colmap_w2c_to_ns_c2w(qvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    rot_w2c = qvec_to_rotmat(qvec)
    center = -rot_w2c.T @ tvec
    colmap_to_opengl = np.diag([1.0, -1.0, -1.0])
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, :3] = rot_w2c.T @ colmap_to_opengl
    c2w[:3, 3] = center
    return c2w


def read_database_images(database: Path) -> dict[str, tuple[int, int]]:
    with sqlite3.connect(database) as conn:
        rows = conn.execute("select image_id, name, camera_id from images").fetchall()
    return {name: (int(image_id), int(camera_id)) for image_id, name, camera_id in rows}


def load_transforms(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    frames = data.get("frames") or []
    if not frames:
        raise ValueError(f"No frames found in {path}")
    return data


def camera_params(data: dict[str, Any], model: str) -> tuple[int, int, list[float]]:
    width = int(data["w"])
    height = int(data["h"])
    fx = float(data["fl_x"])
    fy = float(data["fl_y"])
    cx = float(data["cx"])
    cy = float(data["cy"])
    if model == "PINHOLE":
        return width, height, [fx, fy, cx, cy]
    if model == "OPENCV":
        return width, height, [
            fx,
            fy,
            cx,
            cy,
            float(data.get("k1", 0.0)),
            float(data.get("k2", 0.0)),
            float(data.get("p1", 0.0)),
            float(data.get("p2", 0.0)),
        ]
    raise ValueError(f"Unsupported camera model: {model}")


def write_text_model(args: argparse.Namespace) -> None:
    transforms = load_transforms(args.transforms)
    db_images = read_database_images(args.database)
    width, height, params = camera_params(transforms, args.camera_model)

    args.output.mkdir(parents=True, exist_ok=True)
    camera_ids = sorted({camera_id for _, camera_id in db_images.values()})
    if len(camera_ids) != 1:
        raise ValueError(f"Expected one shared camera in database, found {camera_ids}")
    camera_id = camera_ids[0]
    params_text = " ".join(f"{value:.17g}" for value in params)
    (args.output / "cameras.txt").write_text(
        "# Camera list with one line of data per camera:\n"
        "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n"
        f"{camera_id} {args.camera_model} {width} {height} {params_text}\n",
        encoding="utf-8",
    )

    image_lines = [
        "# Image list with two lines of data per image:\n",
        "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n",
        "#   POINTS2D[] as (X, Y, POINT3D_ID)\n",
    ]
    missing: list[str] = []
    for frame in transforms["frames"]:
        name = Path(frame["file_path"]).name
        if name not in db_images:
            missing.append(name)
            continue
        image_id, frame_camera_id = db_images[name]
        matrix = np.array(frame["transform_matrix"], dtype=np.float64)
        qvec, tvec = ns_c2w_to_colmap_w2c(matrix)
        q_text = " ".join(f"{value:.17g}" for value in qvec)
        t_text = " ".join(f"{value:.17g}" for value in tvec)
        image_lines.append(f"{image_id} {q_text} {t_text} {frame_camera_id} {name}\n")
        image_lines.append("\n")
    if missing:
        raise ValueError(f"{len(missing)} transform images are absent from database; first missing: {missing[:5]}")
    (args.output / "images.txt").write_text("".join(image_lines), encoding="utf-8")
    (args.output / "points3D.txt").write_text(
        "# 3D point list with one line of data per point:\n"
        "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n",
        encoding="utf-8",
    )

    report = {
        "transforms": str(args.transforms),
        "database": str(args.database),
        "output": str(args.output),
        "camera_model": args.camera_model,
        "camera_id": camera_id,
        "width": width,
        "height": height,
        "params": params,
        "images": len(transforms["frames"]),
    }
    (args.output / "arcore_sparse_init_summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def read_cameras_txt(path: Path) -> dict[int, dict[str, Any]]:
    cameras: dict[int, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        camera_id = int(parts[0])
        model = parts[1]
        params = [float(value) for value in parts[4:]]
        cameras[camera_id] = {
            "model": model,
            "w": int(parts[2]),
            "h": int(parts[3]),
            "params": params,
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
        if len(parts) >= 10:
            images.append(
                {
                    "image_id": int(parts[0]),
                    "qvec": np.array([float(value) for value in parts[1:5]], dtype=np.float64),
                    "tvec": np.array([float(value) for value in parts[5:8]], dtype=np.float64),
                    "camera_id": int(parts[8]),
                    "name": parts[9],
                }
            )
        if idx < len(lines):
            idx += 1
    if not images:
        raise ValueError(f"No images found in {path}")
    return sorted(images, key=lambda item: item["name"])


def camera_to_ns_fields(camera: dict[str, Any]) -> dict[str, Any]:
    params = camera["params"]
    out: dict[str, Any] = {
        "camera_model": "OPENCV" if camera["model"] == "OPENCV" else "PINHOLE",
        "w": camera["w"],
        "h": camera["h"],
        "fl_x": params[0],
        "fl_y": params[1],
        "cx": params[2],
        "cy": params[3],
    }
    if camera["model"] == "OPENCV":
        out.update({
            "k1": params[4],
            "k2": params[5],
            "p1": params[6],
            "p2": params[7],
        })
    else:
        out.update({"k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0})
    return out


def write_refined_transforms(args: argparse.Namespace) -> None:
    cameras = read_cameras_txt(args.cameras)
    images = read_images_txt(args.images)
    first_camera = cameras[images[0]["camera_id"]]
    transforms = camera_to_ns_fields(first_camera)
    transforms["orientation_override"] = "none"
    transforms["frames"] = []
    for image in images:
        camera = cameras[image["camera_id"]]
        frame = camera_to_ns_fields(camera)
        frame["file_path"] = f"images/{image['name']}"
        frame["transform_matrix"] = colmap_w2c_to_ns_c2w(image["qvec"], image["tvec"]).tolist()
        transforms["frames"].append(frame)
    if args.ply is not None:
        transforms["ply_file_path"] = args.ply.name
    args.output.write_text(json.dumps(transforms, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report = {"output": str(args.output), "frames": len(images), "cameras": len(cameras)}
    print(json.dumps(report, indent=2))


def pose_delta(args: argparse.Namespace) -> None:
    original = load_transforms(args.original)
    refined = load_transforms(args.refined)
    refined_by_name = {Path(frame["file_path"]).name: frame for frame in refined["frames"]}
    translations: list[float] = []
    rotations: list[float] = []
    for frame in original["frames"]:
        name = Path(frame["file_path"]).name
        if name not in refined_by_name:
            continue
        a = np.array(frame["transform_matrix"], dtype=np.float64)
        b = np.array(refined_by_name[name]["transform_matrix"], dtype=np.float64)
        translations.append(float(np.linalg.norm(a[:3, 3] - b[:3, 3])))
        rel = a[:3, :3].T @ b[:3, :3]
        cos_angle = max(-1.0, min(1.0, (float(np.trace(rel)) - 1.0) * 0.5))
        rotations.append(math.degrees(math.acos(cos_angle)))
    summary = {
        "frames_compared": len(translations),
        "translation_m": summarize(translations),
        "rotation_deg": summarize(rotations),
    }
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def summarize(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"min": None, "median": None, "mean": None, "max": None}
    arr = np.array(values, dtype=np.float64)
    return {
        "min": float(np.min(arr)),
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "max": float(np.max(arr)),
    }


def parse_model_analyzer(path: Path) -> dict[str, float | int | None]:
    fields = {
        "cameras": None,
        "images": None,
        "registered_images": None,
        "points": None,
        "observations": None,
        "mean_track_length": None,
        "mean_observations_per_image": None,
        "mean_reprojection_error_px": None,
    }
    key_map = {
        "Cameras": "cameras",
        "Images": "images",
        "Registered images": "registered_images",
        "Points": "points",
        "Observations": "observations",
        "Mean track length": "mean_track_length",
        "Mean observations per image": "mean_observations_per_image",
        "Mean reprojection error": "mean_reprojection_error_px",
    }
    if not path.is_file():
        return fields
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if ":" not in line:
            continue
        key, value = [part.strip() for part in line.split(":", 1)]
        out_key = key_map.get(key)
        if out_key is None:
            continue
        value = value.removesuffix("px").strip()
        try:
            number = float(value)
        except ValueError:
            continue
        if out_key in {"cameras", "images", "registered_images", "points", "observations"}:
            fields[out_key] = int(number)
        else:
            fields[out_key] = number
    return fields


def quality_report(args: argparse.Namespace) -> None:
    stats = parse_model_analyzer(args.model_analyzer)
    pose_delta: dict[str, Any] = {}
    if args.pose_delta.is_file():
        pose_delta = json.loads(args.pose_delta.read_text(encoding="utf-8"))

    points = stats.get("points") or 0
    track_length = stats.get("mean_track_length") or 0.0
    train_recommended = bool(points >= args.min_points and track_length >= args.min_track_length)
    report = {
        "model_analyzer": stats,
        "pose_delta_after_ba": pose_delta,
        "thresholds": {
            "min_points": args.min_points,
            "min_track_length": args.min_track_length,
        },
        "train_recommended": train_recommended,
        "recommendation": (
            "sparse quality looks usable for a GS trial"
            if train_recommended
            else "sparse quality is weak; prefer recapture before GS training"
        ),
    }
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


def copy_or_link_images(args: argparse.Namespace) -> None:
    args.output.mkdir(parents=True, exist_ok=True)
    for src in sorted(args.images.glob("*")):
        if not src.is_file():
            continue
        dst = args.output / src.name
        if dst.exists() or dst.is_symlink():
            dst.unlink()
        try:
            dst.symlink_to(src.resolve())
        except OSError:
            shutil.copy2(src, dst)


def print_camera_params(args: argparse.Namespace) -> None:
    transforms = load_transforms(args.transforms)
    _, _, params = camera_params(transforms, args.camera_model)
    print(",".join(f"{value:.17g}" for value in params))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    init = sub.add_parser("write-init")
    init.add_argument("--transforms", type=Path, required=True)
    init.add_argument("--database", type=Path, required=True)
    init.add_argument("--output", type=Path, required=True)
    init.add_argument("--camera-model", choices=["PINHOLE", "OPENCV"], default="OPENCV")
    init.set_defaults(func=write_text_model)

    refined = sub.add_parser("write-refined-transforms")
    refined.add_argument("--cameras", type=Path, required=True)
    refined.add_argument("--images", type=Path, required=True)
    refined.add_argument("--output", type=Path, required=True)
    refined.add_argument("--ply", type=Path)
    refined.set_defaults(func=write_refined_transforms)

    delta = sub.add_parser("pose-delta")
    delta.add_argument("--original", type=Path, required=True)
    delta.add_argument("--refined", type=Path, required=True)
    delta.add_argument("--output", type=Path, required=True)
    delta.set_defaults(func=pose_delta)

    quality = sub.add_parser("quality-report")
    quality.add_argument("--model-analyzer", type=Path, required=True)
    quality.add_argument("--pose-delta", type=Path, required=True)
    quality.add_argument("--output", type=Path, required=True)
    quality.add_argument("--min-points", type=int, default=3000)
    quality.add_argument("--min-track-length", type=float, default=3.0)
    quality.set_defaults(func=quality_report)

    copier = sub.add_parser("copy-images")
    copier.add_argument("--images", type=Path, required=True)
    copier.add_argument("--output", type=Path, required=True)
    copier.set_defaults(func=copy_or_link_images)

    cam = sub.add_parser("camera-params")
    cam.add_argument("--transforms", type=Path, required=True)
    cam.add_argument("--camera-model", choices=["PINHOLE", "OPENCV"], default="OPENCV")
    cam.set_defaults(func=print_camera_params)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
