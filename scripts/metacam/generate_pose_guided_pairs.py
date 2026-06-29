#!/usr/bin/env python3
"""Generate COLMAP match pairs from capture order and ARCore camera centers."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load_frames(path: Path) -> tuple[list[str], np.ndarray]:
    data = json.loads(path.read_text(encoding="utf-8"))
    frames = data.get("frames", [])
    if len(frames) < 2:
        raise ValueError("transforms.json must contain at least two frames")

    names: list[str] = []
    centers: list[np.ndarray] = []
    for frame in frames:
        name = Path(frame["file_path"]).name
        matrix = np.asarray(frame["transform_matrix"], dtype=np.float64)
        if matrix.shape != (4, 4) or not np.isfinite(matrix).all():
            raise ValueError(f"invalid transform for {name}")
        names.append(name)
        centers.append(matrix[:3, 3])
    if len(set(names)) != len(names):
        raise ValueError("frame file names must be unique")
    return names, np.stack(centers)


def read_existing(path: Path | None, name_to_index: dict[str, int]) -> set[tuple[int, int]]:
    pairs: set[tuple[int, int]] = set()
    if path is None:
        return pairs
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        fields = line.split()
        if not fields:
            continue
        if len(fields) != 2 or fields[0] not in name_to_index or fields[1] not in name_to_index:
            raise ValueError(f"invalid pair at {path}:{line_number}")
        a, b = name_to_index[fields[0]], name_to_index[fields[1]]
        if a != b:
            pairs.add((min(a, b), max(a, b)))
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transforms", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--temporal-overlap", type=int, required=True)
    parser.add_argument("--spatial-neighbors", type=int, required=True)
    parser.add_argument("--max-distance", type=float, required=True)
    parser.add_argument("--existing-pairs", type=Path)
    parser.add_argument(
        "--output-new-only",
        action="store_true",
        help="write only pairs absent from --existing-pairs while reporting the full union",
    )
    args = parser.parse_args()

    if args.temporal_overlap < 0 or args.spatial_neighbors < 0 or args.max_distance <= 0:
        parser.error("neighbor counts must be non-negative and max-distance must be positive")

    names, centers = load_frames(args.transforms)
    name_to_index = {name: index for index, name in enumerate(names)}
    existing = read_existing(args.existing_pairs, name_to_index)

    temporal: set[tuple[int, int]] = set()
    for i in range(len(names)):
        for j in range(i + 1, min(len(names), i + args.temporal_overlap + 1)):
            temporal.add((i, j))

    spatial: set[tuple[int, int]] = set()
    for i in range(len(names)):
        distances = np.linalg.norm(centers - centers[i], axis=1)
        candidates = [
            j
            for j in range(len(names))
            if j != i
            and abs(j - i) > args.temporal_overlap
            and distances[j] <= args.max_distance
        ]
        candidates.sort(key=lambda j: (float(distances[j]), j))
        for j in candidates[: args.spatial_neighbors]:
            spatial.add((min(i, j), max(i, j)))

    generated = temporal | spatial
    pairs = existing | generated
    output_pairs = pairs - existing if args.output_new_only else pairs
    ordered = sorted(output_pairs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(f"{names[i]} {names[j]}\n" for i, j in ordered), encoding="utf-8"
    )

    total_possible = len(names) * (len(names) - 1) // 2
    report = {
        "image_count": len(names),
        "pair_count": len(pairs),
        "total_possible_pairs": total_possible,
        "pair_fraction": len(pairs) / total_possible if total_possible else 0.0,
        "temporal_pair_count": len(temporal),
        "spatial_pair_count": len(spatial),
        "spatial_only_pair_count": len(spatial - temporal),
        "existing_pair_count": len(existing),
        "new_pair_count": len(pairs - existing),
        "output_pair_count": len(output_pairs),
        "parameters": {
            "temporal_overlap": args.temporal_overlap,
            "spatial_neighbors": args.spatial_neighbors,
            "max_distance_m": args.max_distance,
        },
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
