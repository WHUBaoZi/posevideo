#!/usr/bin/env python3
"""Evaluate a COLMAP model report against the PoseVideo training gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quality-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image-count", type=int, required=True)
    parser.add_argument("--min-points", type=int, default=10000)
    parser.add_argument("--min-points-per-image", type=int, default=150)
    parser.add_argument("--min-track-length", type=float, default=3.0)
    parser.add_argument("--min-observations-per-image", type=float, default=800.0)
    parser.add_argument("--max-reprojection-error", type=float, default=2.5)
    args = parser.parse_args()

    quality = json.loads(args.quality_report.read_text(encoding="utf-8"))
    stats = quality.get("model_analyzer", quality)
    required_points = max(args.min_points, args.min_points_per_image * args.image_count)
    values = {
        "points": stats.get("points"),
        "mean_track_length": stats.get("mean_track_length"),
        "mean_observations_per_image": stats.get("mean_observations_per_image"),
        "mean_reprojection_error_px": stats.get("mean_reprojection_error_px"),
    }
    checks = {
        "points": values["points"] is not None and values["points"] >= required_points,
        "mean_track_length": values["mean_track_length"] is not None
        and values["mean_track_length"] >= args.min_track_length,
        "mean_observations_per_image": values["mean_observations_per_image"] is not None
        and values["mean_observations_per_image"] >= args.min_observations_per_image,
        "mean_reprojection_error_px": values["mean_reprojection_error_px"] is not None
        and values["mean_reprojection_error_px"] <= args.max_reprojection_error,
    }
    report = {
        "passed": all(checks.values()),
        "image_count": args.image_count,
        "values": values,
        "thresholds": {
            "min_points": required_points,
            "min_points_base": args.min_points,
            "min_points_per_image": args.min_points_per_image,
            "min_track_length": args.min_track_length,
            "min_observations_per_image": args.min_observations_per_image,
            "max_reprojection_error_px": args.max_reprojection_error,
        },
        "checks": checks,
        "failed_checks": [name for name, passed in checks.items() if not passed],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
