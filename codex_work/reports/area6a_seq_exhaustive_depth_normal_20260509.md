# Area6a Seq+Exhaustive COLMAP + DN-Splatter Notes - 2026-05-09

## Current Result Locations

New area6a COLMAP canonical result:

`/mnt/data1/baobaozi/metacam/colmap/by_region/area6a/canonical/colmap`

Old canonical backup made before replacement:

`/mnt/data1/baobaozi/metacam/colmap/by_region/area6a/canonical/colmap_backup_pre_seq_exhaustive_20260509_103217`

DN-Splatter dataset work directory:

`/mnt/data1/baobaozi/metacam/3dgs/work/100MSDCF_3_split_dn/outputs/area6a_seq_exhaustive_depth_normal_dn`

Training runs:

- 2k smoke: `/home/baobaozi/metacam/runs/dn_splatter/area6a_seq_exhaustive_depth_normal_2k/unnamed/dn-splatter/2026-05-09_104753`
- 30k full: `/home/baobaozi/metacam/runs/dn_splatter/area6a_seq_exhaustive_depth_normal_full/unnamed/dn-splatter/2026-05-09_104932`

SuperSplat binary PLY exports:

- 2k: `/home/baobaozi/metacam/runs/dn_splatter/area6a_seq_exhaustive_exports/depth_normal_2k/splat.ply`
- 30k full: `/home/baobaozi/metacam/runs/dn_splatter/area6a_seq_exhaustive_exports/depth_normal_full/splat.ply`

Important status: the full area6a pipeline completed. COLMAP canonical was replaced after staging validation. DN preprocessing completed after a dataset-local COLMAP filename fix because `ns-process-data` renamed copied images to `frame_*.JPG` while COLMAP originally stored `_DSC*.JPG`.

## COLMAP Stats

Old canonical backup:

- Registered images: `94 / 133`
- Points: `42,561`
- Observations: `205,019`
- Mean track length: `4.817063`
- Mean observations per image: `2181.053191`
- Mean reprojection error: `0.386266 px`

New Seq+Exhaustive canonical:

- Registered images: `95 / 133`
- Points: `45,379`
- Observations: `217,103`
- Mean track length: `4.784217`
- Mean observations per image: `2285.294737`
- Mean reprojection error: `0.412030 px`

The new run is only +1 registered image, but has more sparse points and observations. It did not recover most of the missing low-match images, so area6a still has coverage/texture/exposure limitations.

## Dataset Checks

- `transforms.json` frames: `95`
- Copied images: `133`
- `sfm_depths/*.npy`: `95`
- `mono_depth/*_aligned.npy`: `95`
- `normals_from_pretrain/*.png`: `95`
- `sparse_pc.ply`: exists, `1,748,747` bytes
- `align_depth.py` average depth alignment error: `0.084658`

The trained depth reader uses aligned mono-depth files, so `depth_unit_scale_factor=1.0` is the intended setting.

## Training Results

2k smoke:

- Config: `/home/baobaozi/metacam/runs/dn_splatter/area6a_seq_exhaustive_depth_normal_2k/unnamed/dn-splatter/2026-05-09_104753/config.yml`
- Checkpoint: `/home/baobaozi/metacam/runs/dn_splatter/area6a_seq_exhaustive_depth_normal_2k/unnamed/dn-splatter/2026-05-09_104753/nerfstudio_models/step-000001999.ckpt`
- Gaussian count: `378,188`
- Final eval loss shown by trainer: `0.2427`

30k full:

- Config: `/home/baobaozi/metacam/runs/dn_splatter/area6a_seq_exhaustive_depth_normal_full/unnamed/dn-splatter/2026-05-09_104932/config.yml`
- Checkpoint: `/home/baobaozi/metacam/runs/dn_splatter/area6a_seq_exhaustive_depth_normal_full/unnamed/dn-splatter/2026-05-09_104932/nerfstudio_models/step-000029999.ckpt`
- Gaussian count: `646,177`
- Final eval loss shown by trainer: `0.0327`

Both runs finished without NaN in training.

## Export Results

The regular Nerfstudio command:

```bash
ns-export gaussian-splat --load-config <run>/config.yml --output-dir <export_dir>
```

failed for both checkpoints with `values have NaN/Inf in map_to_tensors, only export 0/...`. This appears to be an exporter coordinate-mapping failure rather than a training failure, because the checkpoints load and contain finite Gaussian tensors. I used the existing direct checkpoint exporter instead, then converted ascii PLY to binary little-endian.

Verified binary PLYs:

- `/home/baobaozi/metacam/runs/dn_splatter/area6a_seq_exhaustive_exports/depth_normal_2k/splat.ply`
  - `format binary_little_endian 1.0`
  - `element vertex 378188`
  - size `93,792,155` bytes
- `/home/baobaozi/metacam/runs/dn_splatter/area6a_seq_exhaustive_exports/depth_normal_full/splat.ply`
  - `format binary_little_endian 1.0`
  - `element vertex 646177`
  - size `160,253,427` bytes

## Reproduce COLMAP Rerun

Use CUDA COLMAP, not system COLMAP:

```bash
COLMAP=/home/baobaozi/.pixi/bin/colmap-cuda
IMG=/mnt/data1/baobaozi/metacam/images/by_region/area6a
CANON=/mnt/data1/baobaozi/metacam/colmap/by_region/area6a/canonical/colmap
TS=20260509_103217
BACKUP=/mnt/data1/baobaozi/metacam/colmap/by_region/area6a/canonical/colmap_backup_pre_seq_exhaustive_${TS}
STAGING=/mnt/data1/baobaozi/metacam/colmap/by_region/area6a/canonical/colmap_rerun_area6a_seq_exhaustive_staging
```

Backup old canonical and create staging:

```bash
cp -a "$CANON" "$BACKUP"
rm -rf "$STAGING"
mkdir -p "$STAGING/sparse"
```

Run multi-GPU feature extraction:

```bash
"$COLMAP" feature_extractor \
  --database_path "$STAGING/database.db" \
  --image_path "$IMG" \
  --ImageReader.camera_model SIMPLE_RADIAL \
  --ImageReader.single_camera 1 \
  --FeatureExtraction.use_gpu 1 \
  --FeatureExtraction.gpu_index 0,1,2,3,4,5,6,7 \
  --SiftExtraction.max_num_features 8192
```

Run sequential matching:

```bash
"$COLMAP" sequential_matcher \
  --database_path "$STAGING/database.db" \
  --FeatureMatching.use_gpu 1 \
  --FeatureMatching.gpu_index 0,1,2,3,4,5,6,7 \
  --SequentialMatching.overlap 15 \
  --SequentialMatching.quadratic_overlap 1 \
  --SequentialMatching.loop_detection 0
```

Run exhaustive matching to add global pairs:

```bash
"$COLMAP" exhaustive_matcher \
  --database_path "$STAGING/database.db" \
  --FeatureMatching.use_gpu 1 \
  --FeatureMatching.gpu_index 0,1,2,3,4,5,6,7 \
  --ExhaustiveMatching.block_size 50
```

Run mapper:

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

Replace canonical only after validation:

```bash
rm -rf "$CANON"
mv "$STAGING" "$CANON"
```

## Reproduce DN Dataset Preprocessing

Create DN dataset from new COLMAP:

```bash
DATA=/mnt/data1/baobaozi/metacam/3dgs/work/100MSDCF_3_split_dn/outputs/area6a_seq_exhaustive_depth_normal_dn
IMG=/mnt/data1/baobaozi/metacam/images/by_region/area6a
COLMAP_SRC=/mnt/data1/baobaozi/metacam/colmap/by_region/area6a/canonical/colmap

rm -rf "$DATA"
mkdir -p "$DATA"
cp -a "$COLMAP_SRC" "$DATA/colmap"

env PYTHONNOUSERSITE=1 /home/baobaozi/.pixi/bin/pixi run \
  --manifest-path /home/baobaozi/metacam/3dgs/dn_splatter/pixi.toml \
  ns-process-data images \
  --data "$IMG" \
  --output-dir "$DATA" \
  --skip-colmap \
  --colmap-model-path colmap/sparse/0 \
  --camera-type perspective
```

`ns-process-data` does the Nerfstudio conversion: it copies images into `images/frame_*.JPG`, reads COLMAP cameras/images/points, writes `transforms.json`, and writes a sparse point cloud for training.

Because copied image names become `frame_*.JPG`, fix the dataset-local COLMAP image names before running `align_depth.py`. This does not modify the canonical COLMAP; it only fixes the copy under `$DATA/colmap`.

```bash
TMP=/tmp/area6a_dataset_colmap_txt
rm -rf "$TMP"
mkdir -p "$TMP"

/home/baobaozi/.pixi/bin/colmap-cuda model_converter \
  --input_path "$DATA/colmap/sparse/0" \
  --output_path "$TMP" \
  --output_type TXT

python3 - <<'PY'
from pathlib import Path
import json

DATA = Path("/mnt/data1/baobaozi/metacam/3dgs/work/100MSDCF_3_split_dn/outputs/area6a_seq_exhaustive_depth_normal_dn")
TMP = Path("/tmp/area6a_dataset_colmap_txt")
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

images.write_text("\n".join(out) + "\n")
print(f"changed={changed}; expected={len(id_to_frame)}")
if changed != len(id_to_frame):
    raise SystemExit("COLMAP image name rewrite incomplete")
PY

rm -rf "$DATA/colmap/sparse/0"
mkdir -p "$DATA/colmap/sparse/0"

/home/baobaozi/.pixi/bin/colmap-cuda model_converter \
  --input_path "$TMP" \
  --output_path "$DATA/colmap/sparse/0" \
  --output_type BIN

/home/baobaozi/.pixi/bin/colmap-cuda model_analyzer --path "$DATA/colmap/sparse/0"
```

Then run depth alignment:

```bash
env PYTHONNOUSERSITE=1 /home/baobaozi/.pixi/bin/pixi run \
  --manifest-path /home/baobaozi/metacam/3dgs/dn_splatter/pixi.toml \
  python dn_splatter/scripts/align_depth.py \
  --data "$DATA"
```

If `align_depth.py` fails with `AssertionError` after a previous failed attempt, remove stale depth outputs and rerun:

```bash
rm -rf "$DATA/sfm_depths" "$DATA/mono_depth"
env PYTHONNOUSERSITE=1 /home/baobaozi/.pixi/bin/pixi run \
  --manifest-path /home/baobaozi/metacam/3dgs/dn_splatter/pixi.toml \
  python dn_splatter/scripts/align_depth.py \
  --data "$DATA"
```

Generate normals:

```bash
env PYTHONNOUSERSITE=1 /home/baobaozi/.pixi/bin/pixi run \
  --manifest-path /home/baobaozi/metacam/3dgs/dn_splatter/pixi.toml \
  python dn_splatter/scripts/normals_from_pretrain.py \
  --data-dir "$DATA" \
  --normal-format omnidata
```

## Training Commands

Pick the least-used GPU:

```bash
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader
export CUDA_VISIBLE_DEVICES=<least_used_gpu>
```

Run 2k smoke:

```bash
env PYTHONNOUSERSITE=1 /home/baobaozi/metacam/3dgs/dn_splatter/.pixi/envs/default/bin/ns-train dn-splatter \
  --output-dir /home/baobaozi/metacam/runs/dn_splatter/area6a_seq_exhaustive_depth_normal_2k \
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

Run 30k full if smoke is clean:

```bash
env PYTHONNOUSERSITE=1 /home/baobaozi/metacam/3dgs/dn_splatter/.pixi/envs/default/bin/ns-train dn-splatter \
  --output-dir /home/baobaozi/metacam/runs/dn_splatter/area6a_seq_exhaustive_depth_normal_full \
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

The standard `ns-export gaussian-splat` path currently fails on this run, so use direct checkpoint export plus ascii-to-binary conversion:

```bash
EXPORT_BASE=/home/baobaozi/metacam/runs/dn_splatter/area6a_seq_exhaustive_exports
DATA=/mnt/data1/baobaozi/metacam/3dgs/work/100MSDCF_3_split_dn/outputs/area6a_seq_exhaustive_depth_normal_dn
SCRIPT=/home/baobaozi/metacam/codex_work/scripts/export_tools/export_dn_ckpt_as_gaussian_ply.py
CONVERT=/home/baobaozi/metacam/codex_work/scripts/export_tools/convert_gaussian_ply_ascii_to_binary.py
ENV="env PYTHONNOUSERSITE=1 /home/baobaozi/.pixi/bin/pixi run --manifest-path /home/baobaozi/metacam/3dgs/dn_splatter/pixi.toml python"

mkdir -p "$EXPORT_BASE/depth_normal_2k" "$EXPORT_BASE/depth_normal_full"

$ENV "$SCRIPT" \
  --input-ckpt /home/baobaozi/metacam/runs/dn_splatter/area6a_seq_exhaustive_depth_normal_2k/unnamed/dn-splatter/2026-05-09_104753/nerfstudio_models/step-000001999.ckpt \
  --dataparser-transforms-json /home/baobaozi/metacam/runs/dn_splatter/area6a_seq_exhaustive_depth_normal_2k/unnamed/dn-splatter/2026-05-09_104753/dataparser_transforms.json \
  --dataset-transforms-json "$DATA/transforms.json" \
  --output-saved-ply "$EXPORT_BASE/depth_normal_2k/splat_ascii.ply"

$ENV "$CONVERT" \
  --input-ply "$EXPORT_BASE/depth_normal_2k/splat_ascii.ply" \
  --output-ply "$EXPORT_BASE/depth_normal_2k/splat.ply"

$ENV "$SCRIPT" \
  --input-ckpt /home/baobaozi/metacam/runs/dn_splatter/area6a_seq_exhaustive_depth_normal_full/unnamed/dn-splatter/2026-05-09_104932/nerfstudio_models/step-000029999.ckpt \
  --dataparser-transforms-json /home/baobaozi/metacam/runs/dn_splatter/area6a_seq_exhaustive_depth_normal_full/unnamed/dn-splatter/2026-05-09_104932/dataparser_transforms.json \
  --dataset-transforms-json "$DATA/transforms.json" \
  --output-saved-ply "$EXPORT_BASE/depth_normal_full/splat_ascii.ply"

$ENV "$CONVERT" \
  --input-ply "$EXPORT_BASE/depth_normal_full/splat_ascii.ply" \
  --output-ply "$EXPORT_BASE/depth_normal_full/splat.ply"
```

## Notes

- `depth_unit_scale_factor=1.0` is intentional. `normal_nerfstudio` reads `mono_depth/*_aligned.npy`, which is already aligned to SfM/COLMAP depth scale.
- COLMAP feature extraction and matching can use all 8 GPUs via `gpu_index=0,1,2,3,4,5,6,7`.
- DN-Splatter training remains single-GPU; use `CUDA_VISIBLE_DEVICES` to pick the least-used card.
