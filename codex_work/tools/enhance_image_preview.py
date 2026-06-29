#!/usr/bin/env python3
"""Generate conservative low-light enhancement previews for a folder of images."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}


@dataclass(frozen=True)
class Variant:
    name: str
    description: str
    fn: Callable[[np.ndarray], np.ndarray]


def apply_gamma_bgr(image: np.ndarray, gamma: float) -> np.ndarray:
    lut = np.array(
        [np.clip(((i / 255.0) ** gamma) * 255.0, 0, 255) for i in range(256)],
        dtype=np.uint8,
    )
    return cv2.LUT(image, lut)


def apply_lab_clahe_bgr(
    image: np.ndarray, clip_limit: float, tile_grid_size: tuple[int, int]
) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enhanced = clahe.apply(l_chan)
    merged = cv2.merge((l_enhanced, a_chan, b_chan))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def gamma_v1(image: np.ndarray) -> np.ndarray:
    return apply_gamma_bgr(image, gamma=0.55)


def clahe_v1(image: np.ndarray) -> np.ndarray:
    return apply_lab_clahe_bgr(image, clip_limit=2.0, tile_grid_size=(8, 8))


def gamma_clahe_v1(image: np.ndarray) -> np.ndarray:
    bright = apply_gamma_bgr(image, gamma=0.65)
    return apply_lab_clahe_bgr(bright, clip_limit=1.5, tile_grid_size=(8, 8))


VARIANTS = [
    Variant("gamma_v1", "global gamma=0.55", gamma_v1),
    Variant("clahe_v1", "LAB L-channel CLAHE clip=2.0 tile=8x8", clahe_v1),
    Variant(
        "gamma_clahe_v1",
        "global gamma=0.65 followed by light LAB CLAHE clip=1.5 tile=8x8",
        gamma_clahe_v1,
    ),
]


def image_stats(image: np.ndarray) -> dict[str, float | list[int]]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    p1, p50, p99 = np.percentile(gray, [1, 50, 99])
    return {
        "shape": [int(x) for x in image.shape],
        "gray_mean": float(gray.mean()),
        "gray_p1": float(p1),
        "gray_p50": float(p50),
        "gray_p99": float(p99),
        "sat_hi_ratio": float((gray >= 250).mean()),
        "sat_lo_ratio": float((gray <= 2).mean()),
        "bgr_mean": [float(x) for x in image.mean(axis=(0, 1))],
    }


def resize_to_height(image: np.ndarray, height: int) -> np.ndarray:
    h, w = image.shape[:2]
    width = max(1, int(round(w * height / h)))
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)


def label_image(image: np.ndarray, label: str) -> np.ndarray:
    out = image.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 34), (0, 0, 0), thickness=-1)
    cv2.putText(
        out,
        label,
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return out


def make_pair_preview(original: np.ndarray, enhanced: np.ndarray, label: str) -> np.ndarray:
    left = label_image(resize_to_height(original, 360), "original")
    right = label_image(resize_to_height(enhanced, 360), label)
    return np.concatenate([left, right], axis=1)


def make_contact_sheet(
    originals: list[np.ndarray], enhanced: list[np.ndarray], names: list[str], label: str
) -> np.ndarray:
    rows = []
    for original, enh, name in zip(originals, enhanced, names):
        pair = make_pair_preview(original, enh, f"{label}  {name}")
        rows.append(pair)
    target_w = max(row.shape[1] for row in rows)
    padded = []
    for row in rows:
        if row.shape[1] < target_w:
            pad = np.zeros((row.shape[0], target_w - row.shape[1], 3), dtype=np.uint8)
            row = np.concatenate([row, pad], axis=1)
        padded.append(row)
    return np.concatenate(padded, axis=0)


def evenly_spaced(items: list[Path], count: int) -> list[Path]:
    if len(items) <= count:
        return items
    indices = np.linspace(0, len(items) - 1, count, dtype=int)
    return [items[int(i)] for i in indices]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--preview-count", type=int, default=12)
    args = parser.parse_args()

    input_dir = args.input_dir
    output_dir = args.output_dir
    preview_dir = output_dir / "preview"
    logs_dir = output_dir / "logs"
    preview_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    image_paths = sorted(
        p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
    )
    if not image_paths:
        raise SystemExit(f"No images found in {input_dir}")

    stats: dict[str, object] = {
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "image_count": len(image_paths),
        "variants": {v.name: v.description for v in VARIANTS},
        "images": {},
        "summary": {},
    }
    preview_paths = evenly_spaced(image_paths, args.preview_count)

    for variant in VARIANTS:
        variant_dir = output_dir / f"images_{variant.name}"
        variant_dir.mkdir(parents=True, exist_ok=True)
        variant_stats = []
        preview_originals = []
        preview_enhanced = []
        preview_names = []

        for image_path in image_paths:
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"Failed to read {image_path}")
            enhanced = variant.fn(image)
            out_path = variant_dir / image_path.name
            if not cv2.imwrite(str(out_path), enhanced):
                raise RuntimeError(f"Failed to write {out_path}")

            original_stats = image_stats(image)
            enhanced_stats = image_stats(enhanced)
            variant_stats.append(enhanced_stats)
            stats["images"].setdefault(image_path.name, {"original": original_stats})
            stats["images"][image_path.name][variant.name] = enhanced_stats

            if image_path in preview_paths:
                preview_originals.append(image)
                preview_enhanced.append(enhanced)
                preview_names.append(image_path.name)
                pair = make_pair_preview(image, enhanced, f"{variant.name}  {image_path.name}")
                cv2.imwrite(
                    str(preview_dir / f"original_vs_{variant.name}_{image_path.stem}.jpg"),
                    pair,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 92],
                )

        contact = make_contact_sheet(
            preview_originals, preview_enhanced, preview_names, variant.name
        )
        cv2.imwrite(
            str(preview_dir / f"{variant.name}_contact_sheet.jpg"),
            contact,
            [int(cv2.IMWRITE_JPEG_QUALITY), 92],
        )

        stats["summary"][variant.name] = {
            "gray_mean_mean": float(np.mean([s["gray_mean"] for s in variant_stats])),
            "gray_p50_mean": float(np.mean([s["gray_p50"] for s in variant_stats])),
            "gray_p99_mean": float(np.mean([s["gray_p99"] for s in variant_stats])),
            "sat_hi_ratio_mean": float(np.mean([s["sat_hi_ratio"] for s in variant_stats])),
            "sat_hi_ratio_max": float(np.max([s["sat_hi_ratio"] for s in variant_stats])),
            "sat_lo_ratio_mean": float(np.mean([s["sat_lo_ratio"] for s in variant_stats])),
        }

    original_stats = [
        stats["images"][p.name]["original"] for p in image_paths  # type: ignore[index]
    ]
    stats["summary"]["original"] = {
        "gray_mean_mean": float(np.mean([s["gray_mean"] for s in original_stats])),
        "gray_p50_mean": float(np.mean([s["gray_p50"] for s in original_stats])),
        "gray_p99_mean": float(np.mean([s["gray_p99"] for s in original_stats])),
        "sat_hi_ratio_mean": float(np.mean([s["sat_hi_ratio"] for s in original_stats])),
        "sat_hi_ratio_max": float(np.max([s["sat_hi_ratio"] for s in original_stats])),
        "sat_lo_ratio_mean": float(np.mean([s["sat_lo_ratio"] for s in original_stats])),
    }
    (logs_dir / "enhancement_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats["summary"], indent=2))


if __name__ == "__main__":
    main()
