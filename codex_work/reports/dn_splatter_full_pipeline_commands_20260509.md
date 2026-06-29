# DN-Splatter Full Pipeline Commands - 2026-05-09

This is the reusable command template for the pure-vision DN-Splatter route:

raw images -> CUDA COLMAP -> Nerfstudio dataset -> aligned mono depth -> mono normals -> depth+normal DN-Splatter -> SuperSplat binary PLY.

Default example region: `area6a`.

## 0. Paths And Defaults

Run commands from the repo root unless noted:

```bash
cd /home/baobaozi/metacam

REGION=area6a
DATE_TAG=$(date +%Y%m%d_%H%M%S)
RUN_ID=${DATE_TAG}_pure_vision_seq_exhaustive

REPO=/home/baobaozi/metacam
DNROOT=$REPO/3dgs/dn_splatter
MANIFEST=$DNROOT/pixi.toml
PIXI=/home/baobaozi/.pixi/bin/pixi
COLMAP=/home/baobaozi/.pixi/bin/colmap-cuda

IMG=/mnt/data1/baobaozi/metacam/images/by_region/$REGION
AREA_ROOT=$REPO/outputs/$REGION
RUN_ROOT=$AREA_ROOT/runs/$RUN_ID

CANON=$RUN_ROOT/colmap/current
BACKUP=$RUN_ROOT/colmap/backup_pre_seq_exhaustive_${DATE_TAG}
STAGING=$RUN_ROOT/colmap/staging_seq_exhaustive

DATA=$RUN_ROOT/dataset
RUN_2K=$RUN_ROOT/train/2k
RUN_FULL=$RUN_ROOT/train/full
EXPORT_BASE=$RUN_ROOT/exports

GPU_INDEX=0,1,2,3,4,5,6,7
TRAIN_GPU=0
```

Important:

- Use `/home/baobaozi/.pixi/bin/colmap-cuda`, not `/usr/bin/colmap`. The pixi binary is CUDA-enabled.
- Keep all per-run artifacts under `$RUN_ROOT`; do not write new area outputs into the legacy `/mnt/data1/.../outputs` or `/home/.../runs/dn_splatter` folders.
- `/home/baobaozi/metacam/outputs/<region>` is the active output root. The old `/home/baobaozi/metacam/runs` and `/home/baobaozi/metacam/outputs/unnamed` entries have been cleaned up.
- COLMAP feature extraction and matching can use multiple GPUs via `gpu_index`.
- DN-Splatter training is single-GPU; choose one idle card with `CUDA_VISIBLE_DEVICES`.
- This template does not use LiDAR. LiDAR can later replace `sfm_depths` and/or the Gaussian seed.

Quick checks:

```bash
"$COLMAP" -h | head
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader
mkdir -p "$RUN_ROOT/colmap" "$RUN_ROOT/train" "$RUN_ROOT/exports" "$AREA_ROOT/inputs"
find "$IMG" -maxdepth 1 -type f | wc -l
```

## 1. CUDA COLMAP Rerun

Always run to staging first. Replace canonical only after validation.

If you are rerunning from an existing canonical COLMAP, copy it into the run backup before replacing it. If there is no prior canonical for this run, skip the `cp`.

```bash
rm -rf "$STAGING"
mkdir -p "$STAGING/sparse"
```

Feature extraction:

```bash
"$COLMAP" feature_extractor \
  --database_path "$STAGING/database.db" \
  --image_path "$IMG" \
  --ImageReader.camera_model SIMPLE_RADIAL \
  --ImageReader.single_camera 1 \
  --FeatureExtraction.use_gpu 1 \
  --FeatureExtraction.gpu_index "$GPU_INDEX" \
  --SiftExtraction.max_num_features 8192
```

Sequential matching:

```bash
"$COLMAP" sequential_matcher \
  --database_path "$STAGING/database.db" \
  --FeatureMatching.use_gpu 1 \
  --FeatureMatching.gpu_index "$GPU_INDEX" \
  --SequentialMatching.overlap 15 \
  --SequentialMatching.quadratic_overlap 1 \
  --SequentialMatching.loop_detection 0
```

Exhaustive matching:

```bash
"$COLMAP" exhaustive_matcher \
  --database_path "$STAGING/database.db" \
  --FeatureMatching.use_gpu 1 \
  --FeatureMatching.gpu_index "$GPU_INDEX" \
  --ExhaustiveMatching.block_size 50
```

Mapping:

```bash
"$COLMAP" mapper \
  --database_path "$STAGING/database.db" \
  --image_path "$IMG" \
  --output_path "$STAGING/sparse"
```

Validate staging:

```bash
"$COLMAP" model_analyzer --path "$STAGING/sparse/0"
ls -lh "$STAGING/database.db" "$STAGING/sparse/0"/{cameras.bin,images.bin,points3D.bin}
```

Promote staging into the run's current COLMAP:

```bash
rm -rf "$CANON"
mv "$STAGING" "$CANON"
```

Useful COLMAP knobs:

- `GPU_INDEX`: use fewer GPUs if another process is occupying some cards.
- `SiftExtraction.max_num_features`: raise for more features on hard scenes; costs time and memory.
- `SequentialMatching.overlap`: larger values match more neighboring frames; useful for video-like ordered image sets.
- `SequentialMatching.quadratic_overlap`: adds broader temporal links; useful when motion is smooth but can add work.
- `SequentialMatching.loop_detection`: keep `0` unless vocabulary-tree loop detection is configured and known good.
- `ExhaustiveMatching.block_size`: larger can be faster but uses more GPU memory.
- Matching strategy: default here is `Seq+Exhaustive`. For small unordered sets, exhaustive alone may be enough; for ordered capture, sequential first is a good baseline.

## 2. Nerfstudio / DN Dataset Preprocessing

Create a fresh DN dataset from the run COLMAP result:

```bash
rm -rf "$DATA"
mkdir -p "$DATA"
cp -a "$CANON" "$DATA/colmap"

env PYTHONNOUSERSITE=1 "$PIXI" run \
  --manifest-path "$MANIFEST" \
  ns-process-data images \
  --data "$IMG" \
  --output-dir "$DATA" \
  --skip-colmap \
  --colmap-model-path colmap/sparse/0 \
  --camera-type perspective
```

`ns-process-data` does not rerun COLMAP when `--skip-colmap` is set. It consumes the supplied COLMAP model, copies images into `images/frame_*.JPG`, writes `transforms.json`, and exports `sparse_pc.ply`.

Because copied image names become `frame_*.JPG`, fix only the dataset-local COLMAP image names before `align_depth.py`. This does not modify canonical COLMAP.

```bash
TMP=/tmp/${REGION}_dataset_colmap_txt
rm -rf "$TMP"
mkdir -p "$TMP"

"$COLMAP" model_converter \
  --input_path "$DATA/colmap/sparse/0" \
  --output_path "$TMP" \
  --output_type TXT

python3 - <<PY
from pathlib import Path
import json

DATA = Path("$DATA")
TMP = Path("$TMP")
t = json.loads((DATA / "transforms.json").read_text())
id_to_frame = {str(f["colmap_im_id"]): Path(f["file_path"]).name for f in t["frames"]}

images = TMP / "images.txt"
out = []
changed = 0
for line in images.read_text().splitlines():
    if line and not line.startswith("#"):
        parts = line.split()
        if len(parts) >= 10 and parts[9].lower().endswith((".jpg", ".jpeg", ".png")):
            image_id = parts[0]
            if image_id in id_to_frame:
                parts[9] = id_to_frame[image_id]
                line = " ".join(parts)
                changed += 1
    out.append(line)

images.write_text("\\n".join(out) + "\\n")
print(f"changed={changed}; expected={len(id_to_frame)}")
if changed != len(id_to_frame):
    raise SystemExit("COLMAP image name rewrite incomplete")
PY

rm -rf "$DATA/colmap/sparse/0"
mkdir -p "$DATA/colmap/sparse/0"

"$COLMAP" model_converter \
  --input_path "$TMP" \
  --output_path "$DATA/colmap/sparse/0" \
  --output_type BIN

"$COLMAP" model_analyzer --path "$DATA/colmap/sparse/0"
```

Generate SfM depths, mono depths, and aligned mono depths:

```bash
rm -rf "$DATA/sfm_depths" "$DATA/mono_depth"

env PYTHONNOUSERSITE=1 "$PIXI" run \
  --manifest-path "$MANIFEST" \
  python "$DNROOT/dn_splatter/scripts/align_depth.py" \
  --data "$DATA"
```

Generate monocular normals:

```bash
rm -rf "$DATA/normals_from_pretrain"

env PYTHONNOUSERSITE=1 "$PIXI" run \
  --manifest-path "$MANIFEST" \
  python "$DNROOT/dn_splatter/scripts/normals_from_pretrain.py" \
  --data-dir "$DATA" \
  --normal-format omnidata
```

Validate dataset:

```bash
env PYTHONNOUSERSITE=1 "$PIXI" run --manifest-path "$MANIFEST" python - <<PY
from pathlib import Path
import json
DATA = Path("$DATA")
t = json.loads((DATA / "transforms.json").read_text())
print("frames", len(t["frames"]))
print("images", len(list((DATA / "images").glob("*"))))
print("sfm_depths", len(list((DATA / "sfm_depths").glob("*.npy"))))
print("mono_depth_aligned", len(list((DATA / "mono_depth").glob("*_aligned.npy"))))
print("normals", len(list((DATA / "normals_from_pretrain").glob("*.png"))))
print("sparse_pc", (DATA / "sparse_pc.ply").exists())
PY
```

Depth notes:

- `normal-nerfstudio` reads `mono_depth/*_aligned.npy` first.
- Use `--depth-unit-scale-factor 1.0` when training on `*_aligned.npy`; these depths are already aligned to SfM/COLMAP scale.
- Depth loss uses `depth_tolerance=0.1` by default, so pixels with `gt_depth <= 0.1` are ignored.
- If COLMAP sparse coverage is poor, `align_depth.py` can produce all-zero or mostly-zero aligned depth for some frames. Then those frames have little or no depth supervision.

Optional aligned-depth coverage check:

```bash
env PYTHONNOUSERSITE=1 "$PIXI" run --manifest-path "$MANIFEST" python - <<PY
from pathlib import Path
import numpy as np
DATA = Path("$DATA")
paths = sorted((DATA / "mono_depth").glob("*_aligned.npy"))
ratios = []
for p in paths:
    a = np.load(p).astype(np.float32)
    ratios.append(float((np.isfinite(a) & (a > 0.1)).mean()))
print("num aligned depth maps:", len(paths))
print("valid gt_depth>0.1 mean:", np.mean(ratios) if ratios else None)
print("valid gt_depth>0.1 median:", np.median(ratios) if ratios else None)
print("worst 10:")
for name, ratio in sorted(zip([p.name for p in paths], ratios), key=lambda x: x[1])[:10]:
    print(name, ratio)
PY
```

## 3. DN-Splatter Training

Pick a single idle GPU:

```bash
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader
export CUDA_VISIBLE_DEVICES=$TRAIN_GPU
export PYTHONNOUSERSITE=1
export CUDA_HOME=$DNROOT/.pixi/envs/default
export PATH=$DNROOT/.pixi/envs/default/bin:$PATH
export LD_LIBRARY_PATH=$DNROOT/.pixi/envs/default/lib:${LD_LIBRARY_PATH:-}
```

2k smoke test:

```bash
"$DNROOT/.pixi/envs/default/bin/ns-train" dn-splatter \
  --output-dir "$RUN_2K" \
  --max-num-iterations 2000 \
  --pipeline.model.use-depth-loss True \
  --pipeline.model.depth-loss-type EdgeAwareLogL1 \
  --pipeline.model.depth-lambda 0.05 \
  --pipeline.model.use-normal-loss True \
  --pipeline.model.use-normal-tv-loss True \
  --pipeline.model.normal-supervision mono \
  --vis tensorboard \
  normal-nerfstudio \
  --data "$DATA" \
  --normal-format omnidata \
  --depth-unit-scale-factor 1.0
```

30k full run:

```bash
"$DNROOT/.pixi/envs/default/bin/ns-train" dn-splatter \
  --output-dir "$RUN_FULL" \
  --max-num-iterations 30000 \
  --steps-per-save 5000 \
  --pipeline.model.use-depth-loss True \
  --pipeline.model.depth-loss-type EdgeAwareLogL1 \
  --pipeline.model.depth-lambda 0.05 \
  --pipeline.model.use-normal-loss True \
  --pipeline.model.use-normal-tv-loss True \
  --pipeline.model.normal-supervision mono \
  --vis tensorboard \
  normal-nerfstudio \
  --data "$DATA" \
  --normal-format omnidata \
  --depth-unit-scale-factor 1.0
```

Parameter notes:

- `depth_lambda=0.05`: current visual baseline. Higher values make depth stronger but can over-constrain bad aligned depth.
- `EdgeAwareLogL1`: depth loss weighted by image edges; default used in these runs.
- `normal_supervision=mono`: supervise rendered normals with monocular normal maps.
- `normal_format=omnidata`: matches `normals_from_pretrain.py --normal-format omnidata`.
- `use_normal_tv_loss=True`: smooths predicted normals.
- `depth_unit_scale_factor=1.0`: correct for aligned `.npy` mono depth.

Find configs/checkpoints:

```bash
find "$RUN_2K" "$RUN_FULL" -maxdepth 5 -type f \( -name config.yml -o -name '*.ckpt' \) -printf '%p %s\n' | sort
```

Read Gaussian counts:

```bash
env PYTHONNOUSERSITE=1 "$PIXI" run --manifest-path "$MANIFEST" python - <<PY
from pathlib import Path
import torch
for root in [Path("$RUN_2K"), Path("$RUN_FULL")]:
    for ckpt in sorted(root.glob("**/nerfstudio_models/*.ckpt")):
        obj = torch.load(ckpt, map_location="cpu")
        state = obj.get("pipeline", obj)
        shape = None
        for k, v in state.items():
            if "gauss_params.means" in k:
                shape = tuple(v.shape)
                break
        print(ckpt, shape)
PY
```

## 4. SuperSplat Binary PLY Export

The standard Nerfstudio exporter may fail on some runs with:

`values have NaN/Inf in map_to_tensors, only export 0/...`

Prefer direct checkpoint export plus ascii-to-binary conversion:

```bash
SCRIPT=$REPO/codex_work/scripts/export_tools/export_dn_ckpt_as_gaussian_ply.py
CONVERT=$REPO/codex_work/scripts/export_tools/convert_gaussian_ply_ascii_to_binary.py
PYENV="env PYTHONNOUSERSITE=1 $PIXI run --manifest-path $MANIFEST python"

RUN_2K_DIR=$(find "$RUN_2K" -name config.yml -printf '%h\n' | sort | tail -1)
RUN_FULL_DIR=$(find "$RUN_FULL" -name config.yml -printf '%h\n' | sort | tail -1)
CKPT_2K=$(find "$RUN_2K_DIR/nerfstudio_models" -name '*.ckpt' | sort | tail -1)
CKPT_FULL=$(find "$RUN_FULL_DIR/nerfstudio_models" -name '*.ckpt' | sort | tail -1)

mkdir -p "$EXPORT_BASE/depth_normal_2k" "$EXPORT_BASE/depth_normal_full"

$PYENV "$SCRIPT" \
  --input-ckpt "$CKPT_2K" \
  --dataparser-transforms-json "$RUN_2K_DIR/dataparser_transforms.json" \
  --dataset-transforms-json "$DATA/transforms.json" \
  --output-saved-ply "$EXPORT_BASE/depth_normal_2k/splat_ascii.ply"

$PYENV "$CONVERT" \
  --input-ply "$EXPORT_BASE/depth_normal_2k/splat_ascii.ply" \
  --output-ply "$EXPORT_BASE/depth_normal_2k/splat.ply"

$PYENV "$SCRIPT" \
  --input-ckpt "$CKPT_FULL" \
  --dataparser-transforms-json "$RUN_FULL_DIR/dataparser_transforms.json" \
  --dataset-transforms-json "$DATA/transforms.json" \
  --output-saved-ply "$EXPORT_BASE/depth_normal_full/splat_ascii.ply"

$PYENV "$CONVERT" \
  --input-ply "$EXPORT_BASE/depth_normal_full/splat_ascii.ply" \
  --output-ply "$EXPORT_BASE/depth_normal_full/splat.ply"
```

Validate PLY headers:

```bash
python3 - <<PY
from pathlib import Path
for p in sorted(Path("$EXPORT_BASE").glob("*/splat.ply")):
    with p.open("rb") as f:
        lines = []
        while True:
            line = f.readline().decode("ascii", "replace").rstrip("\\n")
            lines.append(line)
            if line == "end_header" or len(lines) > 40:
                break
    fmt = next((line for line in lines if line.startswith("format ")), "")
    elem = next((line for line in lines if line.startswith("element vertex ")), "")
    print(p)
    print("size", p.stat().st_size, fmt, elem)
PY
```

Download examples from a local machine:

```bash
scp <ssh_alias_or_user@host>:$EXPORT_BASE/depth_normal_full/splat.ply .
scp <ssh_alias_or_user@host>:$DATA/sparse_pc.ply .
```

## 5. LiDAR Extension Placeholder

For scenes where COLMAP sparse coverage is poor, LiDAR can improve two parts:

- Replace `sfm_depths` by projecting registered LiDAR into each camera, then run mono-depth alignment from denser depth anchors.
- Replace or supplement `sparse_pc.ply` as the Gaussian seed.

The registered LiDAR should be in the same coordinate frame as the dataset `transforms.json` / `sparse_pc.ply`. A typical target path is:

```bash
$DATA/Lidar.ply
```

After LiDAR registration, use the area6d LiDAR scripts as reference before rerunning `align_depth.py` and training.

## 6. Area6a Reference Result

Current area6a run was migrated into the unified layout:

- Images: `/mnt/data1/baobaozi/metacam/images/by_region/area6a`
- Run root: `/home/baobaozi/metacam/outputs/area6a/runs/20260509_104932_pure_vision_seq_exhaustive`
- COLMAP current: `/home/baobaozi/metacam/outputs/area6a/runs/20260509_104932_pure_vision_seq_exhaustive/colmap/current`
- DN dataset: `/home/baobaozi/metacam/outputs/area6a/runs/20260509_104932_pure_vision_seq_exhaustive/dataset`
- 30k full run: `/home/baobaozi/metacam/outputs/area6a/runs/20260509_104932_pure_vision_seq_exhaustive/train/full`
- Full SuperSplat PLY: `/home/baobaozi/metacam/outputs/area6a/runs/20260509_104932_pure_vision_seq_exhaustive/exports/depth_normal_full/splat.ply`
- LiDAR transforms: `/home/baobaozi/metacam/outputs/area6a/inputs/lidar`

COLMAP stats:

- Old canonical backup: `94 / 133` registered, `42,561` points, `0.386266 px`
- New Seq+Exhaustive canonical: `95 / 133` registered, `45,379` points, `0.412030 px`

Dataset checks:

- `transforms.json`: `95` frames
- `sfm_depths/*.npy`: `95`
- `mono_depth/*_aligned.npy`: `95`
- `normals_from_pretrain/*.png`: `95`
- `sparse_pc.ply`: exists

Training/export:

- 2k smoke: `378,188` Gaussians, final eval loss `0.2427`
- 30k full: `646,177` Gaussians, final eval loss `0.0327`
- Full binary PLY: `format binary_little_endian 1.0`, `element vertex 646177`, size `160,253,427` bytes

Important observation:

- area6a COLMAP sparse coverage is weak. Many aligned depth maps have low valid-pixel ratio after `gt_depth > 0.1`, so depth supervision is sparse despite the original mono depth being dense.
