"""Align mono depth to LiDAR-projected depth maps for geometry validation."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from dn_splatter.scripts.metacam_lidar_utils import load_json, save_json, summarize_depth


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--depth-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--summary-path", type=Path, required=True)
    parser.add_argument("--min-align-depth", type=float, default=0.05)
    parser.add_argument("--max-align-depth", type=float, default=30.0)
    parser.add_argument("--min-align-points", type=int, default=200)
    parser.add_argument("--max-skipped-ratio", type=float, default=0.2)
    return parser.parse_args()


def robust_affine_align(mono: np.ndarray, target: np.ndarray, mask: np.ndarray) -> tuple[float, float, int]:
    x = mono[mask].astype(np.float64)
    y = target[mask].astype(np.float64)
    keep = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    x = x[keep]
    y = y[keep]
    if len(x) == 0:
        raise ValueError("no valid points")

    inliers = np.ones(len(x), dtype=bool)
    scale = 1.0
    shift = 0.0
    for _ in range(6):
        xi = x[inliers]
        yi = y[inliers]
        if len(xi) < 2:
            break
        a = np.stack([xi, np.ones_like(xi)], axis=1)
        scale, shift = np.linalg.lstsq(a, yi, rcond=None)[0]
        residual = np.abs(scale * x + shift - y)
        med = np.median(residual)
        mad = np.median(np.abs(residual - med))
        threshold = med + 3.0 * max(1.4826 * mad, 1e-6)
        new_inliers = residual <= threshold
        if np.array_equal(new_inliers, inliers):
            break
        inliers = new_inliers
    return float(scale), float(shift), int(np.count_nonzero(inliers))


def load_mono_depth(mono_dir: Path, stem: str) -> np.ndarray:
    path = mono_dir / f"{stem}.npy"
    if not path.exists():
        raise FileNotFoundError(path)
    depth = np.load(path).astype(np.float32)
    if depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    return depth


def main() -> None:
    args = parse_args()
    meta = load_json(args.dataset / "transforms.json")
    mono_dir = args.dataset / "mono_depth"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame_summaries = []
    skipped = 0

    for idx, frame in enumerate(meta["frames"]):
        stem = Path(frame["file_path"]).stem
        lidar_path = args.depth_dir / f"{stem}.npy"
        if not lidar_path.exists():
            raise FileNotFoundError(lidar_path)
        lidar = np.load(lidar_path).astype(np.float32)
        mono = load_mono_depth(mono_dir, stem)
        if mono.shape != lidar.shape:
            raise ValueError(f"Shape mismatch for {stem}: mono {mono.shape}, lidar {lidar.shape}")

        valid = (
            np.isfinite(lidar)
            & np.isfinite(mono)
            & (lidar >= args.min_align_depth)
            & (lidar <= args.max_align_depth)
            & (mono > 0)
        )
        valid_points = int(np.count_nonzero(valid))
        frame_summary = {
            "frame_index": idx,
            "image": frame["file_path"],
            "stem": stem,
            "valid_points": valid_points,
            "valid_ratio": float(valid_points / valid.size),
            "skipped": False,
            "skip_reason": None,
            "lidar_depth": summarize_depth(lidar),
        }
        if valid_points < args.min_align_points:
            frame_summary["skipped"] = True
            frame_summary["skip_reason"] = f"valid_points<{args.min_align_points}"
            skipped += 1
            frame_summaries.append(frame_summary)
            continue

        scale, shift, inlier_points = robust_affine_align(mono, lidar, valid)
        aligned = scale * mono.astype(np.float32) + shift
        aligned[(~np.isfinite(aligned)) | (mono <= 0) | (aligned <= 0)] = 0.0
        np.save(args.output_dir / f"{stem}_aligned.npy", aligned.astype(np.float32))
        frame_summary.update(
            {
                "scale": scale,
                "shift": shift,
                "inlier_points": inlier_points,
                "output_depth": summarize_depth(aligned),
            }
        )
        frame_summaries.append(frame_summary)

    skipped_ratio = skipped / max(len(meta["frames"]), 1)
    summary = {
        "dataset": str(args.dataset),
        "depth_dir": str(args.depth_dir),
        "output_dir": str(args.output_dir),
        "min_align_depth": args.min_align_depth,
        "max_align_depth": args.max_align_depth,
        "min_align_points": args.min_align_points,
        "max_skipped_ratio": args.max_skipped_ratio,
        "frames": len(meta["frames"]),
        "skipped_frames": skipped,
        "skipped_ratio": skipped_ratio,
        "frame_summaries": frame_summaries,
    }
    save_json(args.summary_path, summary)
    if skipped_ratio > args.max_skipped_ratio:
        raise RuntimeError(
            f"Skipped {skipped}/{len(meta['frames'])} frames ({skipped_ratio:.1%}), "
            f"above max {args.max_skipped_ratio:.1%}. See {args.summary_path}"
        )


if __name__ == "__main__":
    main()
