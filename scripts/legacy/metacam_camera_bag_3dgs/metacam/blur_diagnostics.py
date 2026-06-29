#!/usr/bin/env python3
"""Generate COLMAP/FastGS diagnostics for MetaCam blur ablations."""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageEnhance


CAMERA_MODEL_PARAMS = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
}


@dataclass
class Camera:
    id: int
    model: str
    width: int
    height: int
    params: np.ndarray


@dataclass
class ColmapImage:
    id: int
    qvec: np.ndarray
    tvec: np.ndarray
    camera_id: int
    name: str
    xys: np.ndarray
    point3d_ids: np.ndarray


@dataclass
class Point3D:
    id: int
    xyz: np.ndarray
    rgb: tuple[int, int, int]
    error: float


def read_next(fid, num_bytes: int, fmt: str) -> tuple[Any, ...]:
    data = fid.read(num_bytes)
    return struct.unpack("<" + fmt, data)


def read_cameras_binary(path: Path) -> dict[int, Camera]:
    cameras: dict[int, Camera] = {}
    with path.open("rb") as fid:
        count = read_next(fid, 8, "Q")[0]
        for _ in range(count):
            camera_id, model_id, width, height = read_next(fid, 24, "iiQQ")
            if model_id not in CAMERA_MODEL_PARAMS:
                raise ValueError(f"Unsupported camera model id {model_id} in {path}")
            model, nparams = CAMERA_MODEL_PARAMS[model_id]
            params = np.array(read_next(fid, 8 * nparams, "d" * nparams), dtype=np.float64)
            cameras[camera_id] = Camera(camera_id, model, int(width), int(height), params)
    return cameras


def read_images_binary(path: Path) -> dict[int, ColmapImage]:
    images: dict[int, ColmapImage] = {}
    with path.open("rb") as fid:
        count = read_next(fid, 8, "Q")[0]
        for _ in range(count):
            props = read_next(fid, 64, "idddddddi")
            image_id = int(props[0])
            qvec = np.array(props[1:5], dtype=np.float64)
            tvec = np.array(props[5:8], dtype=np.float64)
            camera_id = int(props[8])
            chars = []
            while True:
                c = read_next(fid, 1, "c")[0]
                if c == b"\x00":
                    break
                chars.append(c.decode("utf-8"))
            name = "".join(chars)
            npoints = read_next(fid, 8, "Q")[0]
            if npoints:
                raw = read_next(fid, 24 * npoints, "ddq" * npoints)
                xys = np.column_stack([raw[0::3], raw[1::3]]).astype(np.float64)
                point_ids = np.array(raw[2::3], dtype=np.int64)
            else:
                xys = np.empty((0, 2), dtype=np.float64)
                point_ids = np.empty((0,), dtype=np.int64)
            images[image_id] = ColmapImage(image_id, qvec, tvec, camera_id, name, xys, point_ids)
    return images


def read_points3d_binary(path: Path) -> dict[int, Point3D]:
    points: dict[int, Point3D] = {}
    with path.open("rb") as fid:
        count = read_next(fid, 8, "Q")[0]
        for _ in range(count):
            props = read_next(fid, 43, "QdddBBBd")
            point_id = int(props[0])
            xyz = np.array(props[1:4], dtype=np.float64)
            rgb = (int(props[4]), int(props[5]), int(props[6]))
            error = float(props[7])
            track_len = read_next(fid, 8, "Q")[0]
            if track_len:
                fid.read(8 * track_len)
            points[point_id] = Point3D(point_id, xyz, rgb, error)
    return points


def qvec_to_rotmat(qvec: np.ndarray) -> np.ndarray:
    w, x, y, z = qvec
    return np.array(
        [
            [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * z * x + 2 * w * y],
            [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
            [2 * z * x - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y],
        ],
        dtype=np.float64,
    )


def project(camera: Camera, xyz_cam: np.ndarray) -> np.ndarray:
    z = xyz_cam[:, 2]
    valid = z > 1e-8
    uv = np.full((xyz_cam.shape[0], 2), np.nan, dtype=np.float64)
    if camera.model == "SIMPLE_PINHOLE":
        f, cx, cy = camera.params
        uv[valid, 0] = f * xyz_cam[valid, 0] / z[valid] + cx
        uv[valid, 1] = f * xyz_cam[valid, 1] / z[valid] + cy
    elif camera.model == "PINHOLE":
        fx, fy, cx, cy = camera.params
        uv[valid, 0] = fx * xyz_cam[valid, 0] / z[valid] + cx
        uv[valid, 1] = fy * xyz_cam[valid, 1] / z[valid] + cy
    else:
        raise ValueError(f"Unsupported camera model: {camera.model}")
    return uv


def load_manifest(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text())


def image_meta_from_name(name: str) -> dict[str, Any]:
    match = re.match(r"^(?P<slot>\d+)_(?P<side>left|right)_(?P<view>center|left|right|up|down)_", name)
    if not match:
        return {"slot": None, "side": None, "view": None}
    return {
        "slot": int(match.group("slot")),
        "side": match.group("side"),
        "view": match.group("view"),
    }


def choose_images(images: dict[int, ColmapImage], max_images: int, manifest: dict[str, Any]) -> list[ColmapImage]:
    by_name = {img.name: img for img in images.values()}
    manifest_items = manifest.get("images", [])
    candidates: list[tuple[int, str, str, str]] = []
    if manifest_items:
        for item in manifest_items:
            name = item.get("name")
            if name in by_name:
                candidates.append((int(item.get("slot", 0)), item.get("side", ""), item.get("view", ""), name))
    else:
        for img in images.values():
            meta = image_meta_from_name(img.name)
            candidates.append((meta["slot"] or 0, meta["side"] or "", meta["view"] or "", img.name))

    if not candidates:
        return []
    candidates.sort()
    groups: dict[tuple[str, str], list[tuple[int, str, str, str]]] = {}
    for item in candidates:
        groups.setdefault((item[1], item[2]), []).append(item)

    selected_names: list[str] = []
    per_group = max(1, math.ceil(max_images / max(1, len(groups))))
    for group in sorted(groups):
        items = groups[group]
        if len(items) <= per_group:
            chosen = items
        else:
            idxs = np.linspace(0, len(items) - 1, per_group, dtype=int)
            chosen = [items[int(idx)] for idx in idxs]
        selected_names.extend(item[3] for item in chosen)

    if len(selected_names) > max_images:
        idxs = np.linspace(0, len(selected_names) - 1, max_images, dtype=int)
        selected_names = [selected_names[int(idx)] for idx in idxs]
    return [by_name[name] for name in dict.fromkeys(selected_names)]


def percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(np.asarray(values, dtype=np.float64), pct))


def draw_overlay(
    colmap_dir: Path,
    output_dir: Path,
    image: ColmapImage,
    camera: Camera,
    points: dict[int, Point3D],
) -> dict[str, Any]:
    image_path = colmap_dir / "images" / image.name
    pil = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(pil)
    valid_rows = [(idx, int(pid)) for idx, pid in enumerate(image.point3d_ids) if int(pid) >= 0 and int(pid) in points]
    errors: list[float] = []
    if valid_rows:
        xyz = np.stack([points[pid].xyz for _, pid in valid_rows], axis=0)
        obs = np.stack([image.xys[idx] for idx, _ in valid_rows], axis=0)
        rmat = qvec_to_rotmat(image.qvec)
        xyz_cam = (rmat @ xyz.T).T + image.tvec[None, :]
        uv = project(camera, xyz_cam)
        in_front = xyz_cam[:, 2] > 1e-8
        in_img = (
            in_front
            & np.isfinite(uv[:, 0])
            & (uv[:, 0] >= 0)
            & (uv[:, 0] < camera.width)
            & (uv[:, 1] >= 0)
            & (uv[:, 1] < camera.height)
        )
        for xy_obs, xy_proj, ok in zip(obs, uv, in_img):
            if not ok:
                continue
            err = float(np.linalg.norm(xy_obs - xy_proj))
            errors.append(err)
            x, y = float(xy_obs[0]), float(xy_obs[1])
            px, py = float(xy_proj[0]), float(xy_proj[1])
            color = (0, 255, 80) if err <= 1.0 else (255, 210, 0) if err <= 2.0 else (255, 60, 60)
            draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=color)
            if err > 1.5:
                draw.line((x, y, px, py), fill=(255, 80, 80), width=1)
                draw.rectangle((px - 1, py - 1, px + 1, py + 1), outline=(80, 180, 255))

    out_name = Path(image.name).with_suffix(".overlay.png").name
    out_path = output_dir / out_name
    output_dir.mkdir(parents=True, exist_ok=True)
    pil.save(out_path)
    meta = image_meta_from_name(image.name)
    return {
        "image_id": image.id,
        "name": image.name,
        "side": meta["side"],
        "view": meta["view"],
        "slot": meta["slot"],
        "camera_id": image.camera_id,
        "overlay": str(out_path),
        "observed_points": int((image.point3d_ids >= 0).sum()),
        "projected_points": len(errors),
        "mean_error_px": float(np.mean(errors)) if errors else None,
        "median_error_px": percentile(errors, 50),
        "p95_error_px": percentile(errors, 95),
        "bad_gt_2px_ratio": float(np.mean(np.asarray(errors) > 2.0)) if errors else None,
    }


def run_colmap_reprojection(args: argparse.Namespace) -> None:
    root = args.experiment_root
    colmap_root = root / "colmap"
    output_root = args.output / "colmap_reprojection"
    experiments = [p for p in sorted(colmap_root.iterdir()) if (p / "sparse/0/images.bin").exists()]
    if args.experiments:
        allowed = set(args.experiments.split(","))
        experiments = [p for p in experiments if p.name in allowed]

    summary = []
    for exp_dir in experiments:
        sparse = exp_dir / "sparse/0"
        cameras = read_cameras_binary(sparse / "cameras.bin")
        images = read_images_binary(sparse / "images.bin")
        points = read_points3d_binary(sparse / "points3D.bin")
        selected = choose_images(images, args.max_images, load_manifest(exp_dir / "manifest.json"))
        exp_out = output_root / exp_dir.name
        records = [draw_overlay(exp_dir, exp_out, img, cameras[img.camera_id], points) for img in selected]
        all_errors = [r["mean_error_px"] for r in records if r["mean_error_px"] is not None]
        report = {
            "experiment": exp_dir.name,
            "colmap_dir": str(exp_dir),
            "selected_images": len(records),
            "overlay_dir": str(exp_out),
            "mean_of_image_mean_error_px": float(np.mean(all_errors)) if all_errors else None,
            "median_of_image_mean_error_px": percentile(all_errors, 50),
            "images": records,
        }
        (exp_out / "reprojection_summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
        summary.append(report)

    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "reprojection_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))


def make_triptych(render_path: Path, gt_path: Path, out_path: Path) -> dict[str, Any]:
    render = Image.open(render_path).convert("RGB")
    gt = Image.open(gt_path).convert("RGB")
    diff = ImageChops.difference(render, gt)
    diff = ImageEnhance.Contrast(diff).enhance(3.0)
    w, h = render.size
    canvas = Image.new("RGB", (w * 3, h), (0, 0, 0))
    canvas.paste(gt, (0, 0))
    canvas.paste(render, (w, 0))
    canvas.paste(diff, (w * 2, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    arr = np.asarray(ImageChops.difference(render, gt), dtype=np.float32)
    return {
        "triptych": str(out_path),
        "render": str(render_path),
        "gt": str(gt_path),
        "mean_absdiff_0_255": float(arr.mean()),
        "p95_absdiff_0_255": float(np.percentile(arr, 95)),
    }


def run_fastgs_compare(args: argparse.Namespace) -> None:
    root = args.experiment_root
    fastgs_root = root / "fastgs"
    output_root = args.output / "fastgs_train_render_compare"
    experiments = [p for p in sorted(fastgs_root.iterdir()) if (p / "runs/fastgs_colmap_sparse").exists()]
    if args.experiments:
        allowed = set(args.experiments.split(","))
        experiments = [p for p in experiments if p.name in allowed]

    summary = []
    for exp_dir in experiments:
        subset_summary = output_root / exp_dir.name / "fastgs_compare_summary.json"
        if subset_summary.exists():
            summary.append(json.loads(subset_summary.read_text()))
            continue
        model = exp_dir / "runs/fastgs_colmap_sparse"
        render_dir = model / "train/ours_30000/renders"
        gt_dir = model / "train/ours_30000/gt"
        if not render_dir.exists() or not gt_dir.exists():
            summary.append({
                "experiment": exp_dir.name,
                "model_dir": str(model),
                "status": "missing_render_outputs",
                "expected_render_dir": str(render_dir),
            })
            continue
        renders = sorted(render_dir.glob("*.png"))
        gts = sorted(gt_dir.glob("*.png"))
        count = min(len(renders), len(gts))
        if count == 0:
            summary.append({"experiment": exp_dir.name, "model_dir": str(model), "status": "empty_render_outputs"})
            continue
        idxs = np.linspace(0, count - 1, min(args.max_images, count), dtype=int)
        records = []
        for idx in idxs:
            records.append(make_triptych(renders[int(idx)], gts[int(idx)], output_root / exp_dir.name / f"{int(idx):05d}_gt_render_diff.png"))
        means = [r["mean_absdiff_0_255"] for r in records]
        report = {
            "experiment": exp_dir.name,
            "model_dir": str(model),
            "status": "ok",
            "available_renders": count,
            "compare_dir": str(output_root / exp_dir.name),
            "mean_absdiff_0_255": float(np.mean(means)) if means else None,
            "triptychs": records,
        }
        (output_root / exp_dir.name / "fastgs_compare_summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
        summary.append(report)

    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "fastgs_compare_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))


def find_splatfacto_outputs(dataset_dir: Path | None) -> list[dict[str, Any]]:
    if dataset_dir is None:
        return []
    threedgs = dataset_dir / "outputs/3dgs"
    if not threedgs.exists():
        return []
    outputs = []
    for root in sorted(threedgs.glob("splatfacto*")):
        summary_path = root / "reports/splatfacto_summary.json"
        if summary_path.exists():
            item = json.loads(summary_path.read_text())
        else:
            item = {"output": str(root), "status": "missing_summary"}
        item.setdefault("output", str(root))
        item.setdefault("export_ply", str(root / "exports/splatfacto_splat.ply"))
        item.setdefault("config", None)
        item["export_exists"] = Path(item["export_ply"]).exists()
        outputs.append(item)
    return outputs


def write_diagnostics_summary(args: argparse.Namespace) -> None:
    reproj_path = args.output / "colmap_reprojection/reprojection_summary.json"
    fastgs_path = args.output / "fastgs_train_render_compare/fastgs_compare_summary.json"
    reproj = json.loads(reproj_path.read_text()) if reproj_path.exists() else []
    fastgs = json.loads(fastgs_path.read_text()) if fastgs_path.exists() else []
    splatfacto = find_splatfacto_outputs(args.dataset_dir)
    report = {
        "experiment_root": str(args.experiment_root),
        "diagnostics_dir": str(args.output),
        "colmap_reprojection": reproj,
        "fastgs_train_render_compare": fastgs,
        "splatfacto_baselines": splatfacto,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "diagnostics_summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))

    lines = [
        "# MetaCam Blur Diagnostics",
        "",
        "## COLMAP Reprojection",
        "",
        "| Experiment | Images | Mean image reproj px | Median image reproj px | Overlay dir |",
        "|---|---:|---:|---:|---|",
    ]
    for item in reproj:
        lines.append(
            f"| {item.get('experiment')} | {item.get('selected_images')} | "
            f"{item.get('mean_of_image_mean_error_px')} | {item.get('median_of_image_mean_error_px')} | "
            f"{item.get('overlay_dir')} |"
        )
    lines += [
        "",
        "## FastGS Train Render Compare",
        "",
        "| Experiment | Status | Renders | Mean absdiff | Compare dir |",
        "|---|---|---:|---:|---|",
    ]
    for item in fastgs:
        lines.append(
            f"| {item.get('experiment')} | {item.get('status')} | {item.get('available_renders')} | "
            f"{item.get('mean_absdiff_0_255')} | {item.get('compare_dir')} |"
        )
    lines += [
        "",
        "## Splatfacto Baselines",
        "",
        "| Method | Iterations | Gaussians | PLY | Config |",
        "|---|---:|---:|---|---|",
    ]
    for item in splatfacto:
        lines.append(
            f"| {item.get('method')} | {item.get('iterations')} | {item.get('gaussian_vertices')} | "
            f"{item.get('export_ply')} | {item.get('config')} |"
        )
    (args.output / "diagnostics_summary.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument("--max-images", type=int, default=12)
    parser.add_argument("--experiments", default="")
    parser.add_argument("--mode", choices=["colmap", "fastgs", "summary", "all"], default="all")
    args = parser.parse_args()
    args.experiment_root = args.experiment_root.resolve()
    args.output = args.output.resolve()
    args.dataset_dir = args.dataset_dir.resolve() if args.dataset_dir else None

    if args.mode in ("colmap", "all"):
        run_colmap_reprojection(args)
    if args.mode in ("fastgs", "all"):
        run_fastgs_compare(args)
    if args.mode in ("summary", "all"):
        write_diagnostics_summary(args)


if __name__ == "__main__":
    main()
