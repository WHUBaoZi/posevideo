#!/usr/bin/env python3
"""Render a small FastGS train-view subset for blur diagnostics."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageChops, ImageEnhance


def tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    arr = tensor.detach().clamp(0, 1).mul(255).byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(arr, mode="RGB")


def make_triptych(gt: Image.Image, render: Image.Image, out_path: Path) -> dict:
    diff = ImageChops.difference(render, gt)
    boosted = ImageEnhance.Contrast(diff).enhance(3.0)
    w, h = gt.size
    canvas = Image.new("RGB", (w * 3, h), (0, 0, 0))
    canvas.paste(gt, (0, 0))
    canvas.paste(render, (w, 0))
    canvas.paste(boosted, (w * 2, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    arr = np.asarray(diff, dtype=np.float32)
    return {
        "triptych": str(out_path),
        "mean_absdiff_0_255": float(arr.mean()),
        "p95_absdiff_0_255": float(np.percentile(arr, 95)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fastgs-root", type=Path, required=True)
    parser.add_argument("--model-path", "-m", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iteration", type=int, default=30000)
    parser.add_argument("--max-images", type=int, default=12)
    parser.add_argument("--mult", type=float, default=0.5)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    fastgs_root = args.fastgs_root.resolve()
    sys.path.insert(0, str(fastgs_root))

    from arguments import ModelParams, PipelineParams, get_combined_args
    from gaussian_renderer import GaussianModel, render_fastgs
    from scene import Scene
    from utils.general_utils import safe_state

    fastgs_parser = argparse.ArgumentParser()
    model = ModelParams(fastgs_parser, sentinel=True)
    pipeline = PipelineParams(fastgs_parser)
    fastgs_parser.add_argument("--iteration", default=args.iteration, type=int)
    fastgs_parser.add_argument("--skip_train", action="store_true")
    fastgs_parser.add_argument("--skip_test", action="store_true")
    fastgs_parser.add_argument("--quiet", action="store_true")
    fastgs_parser.add_argument("--mult", type=float, default=args.mult)

    old_argv = sys.argv
    sys.argv = [
        old_argv[0],
        "-m",
        str(args.model_path.resolve()),
        "--iteration",
        str(args.iteration),
        "--quiet",
        "--data_device",
        "cpu",
    ]
    try:
        fastgs_args = get_combined_args(fastgs_parser)
    finally:
        sys.argv = old_argv

    safe_state(True)
    dataset = model.extract(fastgs_args)
    pipe = pipeline.extract(fastgs_args)

    with torch.no_grad():
        gaussians = GaussianModel(dataset.sh_degree, optimizer_type="default")
        scene = Scene(dataset, gaussians, load_iteration=args.iteration, shuffle=False)
        views = scene.getTrainCameras()
        if not views:
            raise SystemExit("No train cameras found")
        idxs = np.linspace(0, len(views) - 1, min(args.max_images, len(views)), dtype=int)
        bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
        records = []
        for idx in idxs:
            view = views[int(idx)]
            rendered = render_fastgs(view, gaussians, pipe, background, args.mult)["render"]
            gt = view.original_image[0:3, :, :]
            render_img = tensor_to_pil(rendered)
            gt_img = tensor_to_pil(gt)
            name = getattr(view, "image_name", f"{int(idx):05d}")
            safe_name = Path(str(name)).stem
            out_path = args.output / f"{int(idx):05d}_{safe_name}_gt_render_diff.png"
            record = make_triptych(gt_img, render_img, out_path)
            record.update({"index": int(idx), "image_name": str(name)})
            records.append(record)

    means = [item["mean_absdiff_0_255"] for item in records]
    report = {
        "experiment": args.model_path.parent.parent.name,
        "model_dir": str(args.model_path.resolve()),
        "status": "ok",
        "available_renders": len(views),
        "selected_renders": len(records),
        "compare_dir": str(args.output.resolve()),
        "mean_absdiff_0_255": float(np.mean(means)) if means else None,
        "triptychs": records,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "fastgs_compare_summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
