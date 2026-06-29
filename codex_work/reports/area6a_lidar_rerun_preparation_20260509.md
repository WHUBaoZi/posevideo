# Area6a LiDAR Rerun Preparation 20260509

## Current Baseline

- Git baseline commit: `df1c1ba baseline after output cleanup`
- Active output root: `/home/baobaozi/metacam/outputs/area6a`
- Raw images remain external:
  `/mnt/data1/baobaozi/metacam/images/by_region/area6a`
- Current pure-vision reference run:
  `/home/baobaozi/metacam/outputs/area6a/runs/20260509_104932_pure_vision_seq_exhaustive`
- LiDAR inputs and transforms:
  `/home/baobaozi/metacam/outputs/area6a/inputs/lidar`

Historical Codex scripts were archived to:

`/home/baobaozi/metacam/temp/archived_codex_scripts_20260509`

They are reference-only and should not be called directly for the next LiDAR
run.

## First LiDAR Run Layout

Create a new run folder:

```bash
RUN_ROOT=/home/baobaozi/metacam/outputs/area6a/runs/$(date +%Y%m%d_%H%M%S)_lidar_seed_lidar_depth_mono_normal
mkdir -p "$RUN_ROOT"/{colmap,dataset,train/2k,train/full,exports,logs,debug}
```

All generated Area6a files for this experiment should stay under `RUN_ROOT`.
Do not write new Area6a artifacts into `/mnt/data1/.../outputs`,
`/home/baobaozi/metacam/runs`, or `/home/baobaozi/metacam/lidar`.

## Geometry Inputs

- Raw LiDAR:
  `outputs/area6a/inputs/lidar/area6a_lidar.ply`
- User-provided aligned sparse reference:
  `outputs/area6a/inputs/lidar/area6a_sparse_align_to_lidar.ply`
- Transform to use for this run:
  `outputs/area6a/inputs/lidar/lidar_to_sparse.json`

The raw LiDAR must be transformed into the current Area6a COLMAP/Nerfstudio
sparse frame before projection or seed creation.

## LiDAR Seed Plan

1. Load raw LiDAR PLY.
2. Apply `lidar_to_sparse`.
3. Crop/filter by camera visibility:
   - point must have positive camera depth in at least one registered frame
   - projected pixel must be inside image bounds
   - point must be within configured near/far depth limits
4. Voxel downsample before training seed export.
   - Start with `voxel_size=0.02` to `0.05` in sparse-frame units.
   - Record input point count, visible point count, and downsampled point count.
5. Assign RGB from training images by multi-view projection.
   - Prefer views where the point is close to the image center and not occluded
     by z-buffer.
   - Use median RGB over valid views if multiple views observe the point.
   - Record how many seed points received RGB and how many used fallback color.

## LiDAR Depth Projection Plan

Generate `dataset/sfm_depths` from LiDAR projection instead of COLMAP sparse
points.

For each registered frame:

1. Transform LiDAR points from sparse/world frame into that camera frame.
2. Project with the exact intrinsics from `transforms.json`.
3. Use camera-frame z-depth for supervision, not Euclidean range.
4. Use z-buffering so each pixel keeps the nearest projected surface.
5. Optionally splat each projected point by a small radius only after the
   single-pixel z-buffer result is verified.
6. Write per-frame depth as `.npy`.
7. Write `_projection_summary.json` with:
   - valid projected point count
   - nonzero pixel count and ratio
   - min/median/max nonzero depth
   - number of z-buffer collisions
   - whether the frame is usable for depth alignment

Zero-depth frames are not acceptable as silent output. They must either raise an
error or be marked as skipped so depth loss does not consume all-zero targets.

## Mono Depth Alignment Plan

The aligned mono depth files read by DN-Splatter should stay in scene/COLMAP
scale, so training should keep:

```bash
normal-nerfstudio --normal-format omnidata --depth-unit-scale-factor 1.0
```

Before training, replace the old fixed-mask alignment with a robust alignment
step that supports:

- `min_align_depth`
- `max_align_depth`
- `min_align_points`
- `alignment_summary.json`

Required behavior:

- align mono depth only on valid LiDAR-projected pixels
- reject frames with too few valid alignment pixels
- record per-frame scale, shift, valid ratio, and output nonzero ratio
- fail loudly when too many frames are invalid
- never silently write mostly/all-zero `*_aligned.npy`

## Normal Plan

First LiDAR run should still use Omnidata mono normals:

```bash
normals_from_pretrain.py --data-dir "$RUN_ROOT/dataset" --normal-format omnidata
```

Do not introduce LiDAR-derived normal supervision in the first pass. LiDAR
normals can be added later after depth projection and seed initialization are
validated.

## Image Brightness

Do not enhance image brightness for the first LiDAR run. Keep the photometric
training distribution identical to the pure-vision reference, so the first
comparison isolates LiDAR seed/depth behavior.

## Validation Gates Before Training

- LiDAR transformed to sparse frame overlaps the pure-vision sparse frame bbox.
- Debug overlay samples show projected LiDAR landing on image structures.
- `_projection_summary.json` reports no silent all-zero frames.
- `alignment_summary.json` reports enough valid aligned depth per frame.
- `mono_depth/*_aligned.npy` has nonzero ratio consistent with LiDAR coverage.
- Only after these pass, run a 2k smoke training and export a binary SuperSplat
  PLY for visual comparison.

## Geometry Validation Run 20260509_140354

Run root:

`/home/baobaozi/metacam/outputs/area6a/runs/20260509_140354_lidar_geometry_validation`

Commands:

```bash
cd /home/baobaozi/metacam/3dgs/dn_splatter

/home/baobaozi/.pixi/bin/pixi run python \
  dn_splatter/scripts/metacam_lidar_project.py

/home/baobaozi/.pixi/bin/pixi run python \
  dn_splatter/scripts/metacam_lidar_align_depth.py \
  --dataset /home/baobaozi/metacam/outputs/area6a/runs/20260509_140354_lidar_geometry_validation/dataset \
  --depth-dir /home/baobaozi/metacam/outputs/area6a/runs/20260509_140354_lidar_geometry_validation/dataset/sfm_depths_zbuffer \
  --output-dir /home/baobaozi/metacam/outputs/area6a/runs/20260509_140354_lidar_geometry_validation/dataset/mono_depth_zbuffer_aligned \
  --summary-path /home/baobaozi/metacam/outputs/area6a/runs/20260509_140354_lidar_geometry_validation/logs/alignment_summary_zbuffer.json

/home/baobaozi/.pixi/bin/pixi run python \
  dn_splatter/scripts/metacam_lidar_align_depth.py \
  --dataset /home/baobaozi/metacam/outputs/area6a/runs/20260509_140354_lidar_geometry_validation/dataset \
  --depth-dir /home/baobaozi/metacam/outputs/area6a/runs/20260509_140354_lidar_geometry_validation/dataset/sfm_depths_splat_r1 \
  --output-dir /home/baobaozi/metacam/outputs/area6a/runs/20260509_140354_lidar_geometry_validation/dataset/mono_depth_splat_r1_aligned \
  --summary-path /home/baobaozi/metacam/outputs/area6a/runs/20260509_140354_lidar_geometry_validation/logs/alignment_summary_splat_r1.json
```

Generated files:

- `lidar/lidar_in_sparse.ply`
- `dataset/lidar_seed.ply`
- `dataset/sfm_depths_zbuffer/*.npy` - 95 frames
- `dataset/sfm_depths_splat_r1/*.npy` - 95 frames
- `dataset/mono_depth_zbuffer_aligned/*_aligned.npy` - 95 frames
- `dataset/mono_depth_splat_r1_aligned/*_aligned.npy` - 95 frames
- `logs/projection_summary.json`
- `logs/alignment_summary_zbuffer.json`
- `logs/alignment_summary_splat_r1.json`
- `debug/overlay_*.jpg` - 8 samples

Projection statistics:

- Input LiDAR points: 339,040
- Visible LiDAR points: 281,791
- Seed points after `voxel_size=0.03`: 281,791
- Seed RGB from images: 281,702 colored, 89 fallback gray
- Projected points per frame: min 3,418, median 21,727, max 34,791
- Strict z-buffer nonzero ratio: min 0.17%, median 1.06%, max 1.69%
- Splat radius 1 nonzero ratio: min 1.50%, median 9.22%, max 14.17%
- Zero-depth frames: 0 for both z-buffer and splat

Alignment statistics:

- z-buffer alignment: 0 skipped frames, valid points min 3,416, median 21,681, max 34,608
- splat-r1 alignment: 0 skipped frames, valid points min 30,612, median 188,610, max 289,946
- Both outputs produced 95 aligned `.npy` files
- Median affine scale is negative for both variants:
  - z-buffer median scale: -0.00278
  - splat-r1 median scale: -0.00276

Important note: the negative median mono-depth scale means the current mono
depth values are not simply positively correlated with LiDAR z-depth over the
sampled pixels. Before using this for training, inspect the overlay images and
aligned-depth behavior. The LiDAR projection itself has good nonzero coverage
and no all-zero frames, but the mono-depth alignment deserves a visual sanity
check before a 2k smoke.

## No-Normal LiDAR 2k Smoke 20260509_143705

Run root:

`/home/baobaozi/metacam/outputs/area6a/runs/20260509_143705_lidar_seed_splat_r1_depth_no_normal_2k`

Purpose:

- Use LiDAR seed initialization.
- Use `splat_r1` LiDAR-aligned mono depth as the standard `mono_depth/*_aligned.npy` input.
- Disable Omnidata normal supervision entirely.
- Run 2k only, then export SuperSplat PLY for visual inspection.

Training command:

```bash
RUN=/home/baobaozi/metacam/outputs/area6a/runs/20260509_143705_lidar_seed_splat_r1_depth_no_normal_2k
cd /home/baobaozi/metacam/3dgs/dn_splatter

CUDA_VISIBLE_DEVICES=1 /home/baobaozi/.pixi/bin/pixi run ns-train dn-splatter \
  --output-dir "$RUN/train/2k" \
  --experiment-name area6a_lidar_seed_splat_r1_depth_no_normal \
  --timestamp 2k \
  --max-num-iterations 2000 \
  --steps-per-save 2000 \
  --viewer.quit-on-train-completion True \
  --pipeline.model.use-depth-loss True \
  --pipeline.model.depth-loss-type EdgeAwareLogL1 \
  --pipeline.model.depth-lambda 0.05 \
  --pipeline.model.use-normal-loss False \
  --pipeline.model.use-normal-tv-loss False \
  normal-nerfstudio \
  --data "$RUN/dataset" \
  --normal-format omnidata \
  --load-normals False \
  --depth-unit-scale-factor 1.0
```

Dataset checks:

- `transforms.json`: 95 frames
- `ply_file_path`: `lidar_seed.ply`
- `mono_depth`: 95 raw `.npy` + 95 `*_aligned.npy`
- `normals_from_pretrain`: intentionally absent

Training checks:

- Config:
  `/home/baobaozi/metacam/outputs/area6a/runs/20260509_143705_lidar_seed_splat_r1_depth_no_normal_2k/train/2k/area6a_lidar_seed_splat_r1_depth_no_normal/dn-splatter/2k/config.yml`
- Checkpoint:
  `/home/baobaozi/metacam/outputs/area6a/runs/20260509_143705_lidar_seed_splat_r1_depth_no_normal_2k/train/2k/area6a_lidar_seed_splat_r1_depth_no_normal/dn-splatter/2k/nerfstudio_models/step-000001999.ckpt`
- `load_normals=False`
- `use_normal_loss=False`
- `use_normal_tv_loss=False`
- `depth_unit_scale_factor=1.0`
- Initial seed points: 281,791
- Training completed without `NaN`, `Traceback`, `Error`, or `Exception` matches in `logs/train_2k.log`

Export:

```bash
RUN=/home/baobaozi/metacam/outputs/area6a/runs/20260509_143705_lidar_seed_splat_r1_depth_no_normal_2k
cd /home/baobaozi/metacam/3dgs/dn_splatter

/home/baobaozi/.pixi/bin/pixi run python \
  /home/baobaozi/metacam/codex_work/tools/export_dn_ckpt_binary_gaussian_ply.py \
  --input-ckpt "$RUN/train/2k/area6a_lidar_seed_splat_r1_depth_no_normal/dn-splatter/2k/nerfstudio_models/step-000001999.ckpt" \
  --dataparser-transforms-json "$RUN/train/2k/area6a_lidar_seed_splat_r1_depth_no_normal/dn-splatter/2k/dataparser_transforms.json" \
  --dataset-transforms-json "$RUN/dataset/transforms.json" \
  --output-ply "$RUN/exports/supersplat/splat.ply"
```

Export result:

- PLY:
  `/home/baobaozi/metacam/outputs/area6a/runs/20260509_143705_lidar_seed_splat_r1_depth_no_normal_2k/exports/supersplat/splat.ply`
- Format: `binary_little_endian 1.0`
- Vertices/Gaussians: 1,205,519
- Size: 285.12 MB

Visual inspection target: compare this no-normal 2k PLY against the pure-vision
full PLY. If LiDAR seed/depth stabilizes walls and reduces floating clutter,
next step is a 30k no-normal full run. If it is worse, test `zbuffer` depth or
fix DN-Splatter depth/normal weighting before trusting full training.

## No-Normal LiDAR 30k Full 20260509_144649

Run root:

`/home/baobaozi/metacam/outputs/area6a/runs/20260509_144649_lidar_seed_splat_r1_depth_no_normal_full_30k`

Purpose:

- Continue the 2k no-normal LiDAR setup to full 30k.
- Keep variables isolated: LiDAR seed + splat-r1 aligned mono depth + RGB loss.
- Keep normal supervision off.

Training command:

```bash
RUN=/home/baobaozi/metacam/outputs/area6a/runs/20260509_144649_lidar_seed_splat_r1_depth_no_normal_full_30k
cd /home/baobaozi/metacam/3dgs/dn_splatter

CUDA_VISIBLE_DEVICES=1 /home/baobaozi/.pixi/bin/pixi run ns-train dn-splatter \
  --output-dir "$RUN/train/full" \
  --experiment-name area6a_lidar_seed_splat_r1_depth_no_normal_full \
  --timestamp full_30k \
  --max-num-iterations 30000 \
  --steps-per-save 5000 \
  --viewer.quit-on-train-completion True \
  --pipeline.model.use-depth-loss True \
  --pipeline.model.depth-loss-type EdgeAwareLogL1 \
  --pipeline.model.depth-lambda 0.05 \
  --pipeline.model.use-normal-loss False \
  --pipeline.model.use-normal-tv-loss False \
  normal-nerfstudio \
  --data "$RUN/dataset" \
  --normal-format omnidata \
  --load-normals False \
  --depth-unit-scale-factor 1.0
```

Training checks:

- Completed step: 29,999 / 30,000
- Config:
  `/home/baobaozi/metacam/outputs/area6a/runs/20260509_144649_lidar_seed_splat_r1_depth_no_normal_full_30k/train/full/area6a_lidar_seed_splat_r1_depth_no_normal_full/dn-splatter/full_30k/config.yml`
- Checkpoint:
  `/home/baobaozi/metacam/outputs/area6a/runs/20260509_144649_lidar_seed_splat_r1_depth_no_normal_full_30k/train/full/area6a_lidar_seed_splat_r1_depth_no_normal_full/dn-splatter/full_30k/nerfstudio_models/step-000029999.ckpt`
- `load_normals=False`
- `use_normal_loss=False`
- `use_normal_tv_loss=False`
- `use_depth_loss=True`
- `depth_unit_scale_factor=1.0`
- Training completed without `nan`, `NaN`, `Traceback`, `Error`, or `Exception` matches in `logs/train_full.log`

Export:

```bash
RUN=/home/baobaozi/metacam/outputs/area6a/runs/20260509_144649_lidar_seed_splat_r1_depth_no_normal_full_30k
cd /home/baobaozi/metacam/3dgs/dn_splatter

/home/baobaozi/.pixi/bin/pixi run python \
  /home/baobaozi/metacam/codex_work/tools/export_dn_ckpt_binary_gaussian_ply.py \
  --input-ckpt "$RUN/train/full/area6a_lidar_seed_splat_r1_depth_no_normal_full/dn-splatter/full_30k/nerfstudio_models/step-000029999.ckpt" \
  --dataparser-transforms-json "$RUN/train/full/area6a_lidar_seed_splat_r1_depth_no_normal_full/dn-splatter/full_30k/dataparser_transforms.json" \
  --dataset-transforms-json "$RUN/dataset/transforms.json" \
  --output-ply "$RUN/exports/supersplat/splat.ply"
```

Export result:

- PLY:
  `/home/baobaozi/metacam/outputs/area6a/runs/20260509_144649_lidar_seed_splat_r1_depth_no_normal_full_30k/exports/supersplat/splat.ply`
- Format: `binary_little_endian 1.0`
- Vertices/Gaussians: 2,001,099
- Size: 473.28 MB

Visual inspection target: compare this 30k no-normal LiDAR PLY against the 2k
smoke and the pure-vision full. If the shape is sharper but texture remains
dark or blurry, the next useful branch is image/photometric quality and depth
alignment quality. If geometry is still unstable, test direct LiDAR depth loss
or stricter LiDAR visibility/masking before reintroducing normal supervision.

## Direct LiDAR Sensor Depth Ablation 20260509_154258

Purpose:

- Test whether geometry collapse in the full no-normal run came from the
  aligned mono depth path.
- In this ablation the training depth is not mono depth aligned by LiDAR.
  Instead, each frame's `transforms.json` entry has `depth_file_path` pointing
  directly to projected LiDAR depth.
- Normal supervision remains completely off.

Shared settings:

- Seed: `dataset/lidar_seed.ply`, 281,791 points
- Frames: 95
- Depth loss: `L1`
- `depth_lambda=1.0`
- `depth_unit_scale_factor=1.0`
- `stop_split_at=5000`
- `load_normals=False`
- `use_normal_loss=False`
- `use_normal_tv_loss=False`
- Snapshots saved every 1000 steps with `save_only_latest_checkpoint=False`

Important note:

- The first completed 10k runs under `train/10k` kept only the latest checkpoint
  because nerfstudio defaults to `save_only_latest_checkpoint=True`.
- I reran both variants under `train/snapshots` with
  `save_only_latest_checkpoint=False` so 2k/5k/10k exports can be inspected.

### splat_r1 direct depth

Run root:

`/home/baobaozi/metacam/outputs/area6a/runs/20260509_154258_lidar_seed_direct_splat_r1_depth_no_normal_10k`

Dataset:

- Depth folder: `dataset/sfm_depths_splat_r1`
- Nonzero depth ratio min/median/max: 1.50% / 9.22% / 14.17%
- Zero-depth frames: 0
- No `mono_depth` or `normals_from_pretrain` in this run dataset

Training checks:

- Config:
  `/home/baobaozi/metacam/outputs/area6a/runs/20260509_154258_lidar_seed_direct_splat_r1_depth_no_normal_10k/train/snapshots/area6a_lidar_seed_direct_splat_r1_depth_no_normal/dn-splatter/snapshots_10k/config.yml`
- Log scan found no `nan`, `NaN`, `Traceback`, `Error`, or `Exception`.

Exports:

- 2k:
  `/home/baobaozi/metacam/outputs/area6a/runs/20260509_154258_lidar_seed_direct_splat_r1_depth_no_normal_10k/exports/supersplat/2k/splat.ply`
  - 1,165,157 Gaussians
  - 275.57 MiB
  - `binary_little_endian 1.0`
- 5k:
  `/home/baobaozi/metacam/outputs/area6a/runs/20260509_154258_lidar_seed_direct_splat_r1_depth_no_normal_10k/exports/supersplat/5k/splat.ply`
  - 5,908,180 Gaussians
  - 1397.35 MiB
  - `binary_little_endian 1.0`
- 10k:
  `/home/baobaozi/metacam/outputs/area6a/runs/20260509_154258_lidar_seed_direct_splat_r1_depth_no_normal_10k/exports/supersplat/10k/splat.ply`
  - 3,839,882 Gaussians
  - 908.18 MiB
  - `binary_little_endian 1.0`

### zbuffer direct depth

Run root:

`/home/baobaozi/metacam/outputs/area6a/runs/20260509_154258_lidar_seed_direct_zbuffer_depth_no_normal_10k`

Dataset:

- Depth folder: `dataset/sfm_depths_zbuffer`
- Nonzero depth ratio min/median/max: 0.17% / 1.06% / 1.69%
- Zero-depth frames: 0
- No `mono_depth` or `normals_from_pretrain` in this run dataset

Training checks:

- Config:
  `/home/baobaozi/metacam/outputs/area6a/runs/20260509_154258_lidar_seed_direct_zbuffer_depth_no_normal_10k/train/snapshots/area6a_lidar_seed_direct_zbuffer_depth_no_normal/dn-splatter/snapshots_10k/config.yml`
- Log scan found no `nan`, `NaN`, `Traceback`, `Error`, or `Exception`.

Exports:

- 2k:
  `/home/baobaozi/metacam/outputs/area6a/runs/20260509_154258_lidar_seed_direct_zbuffer_depth_no_normal_10k/exports/supersplat/2k/splat.ply`
  - 340,187 Gaussians
  - 80.46 MiB
  - `binary_little_endian 1.0`
- 5k:
  `/home/baobaozi/metacam/outputs/area6a/runs/20260509_154258_lidar_seed_direct_zbuffer_depth_no_normal_10k/exports/supersplat/5k/splat.ply`
  - 1,065,976 Gaussians
  - 252.12 MiB
  - `binary_little_endian 1.0`
- 10k:
  `/home/baobaozi/metacam/outputs/area6a/runs/20260509_154258_lidar_seed_direct_zbuffer_depth_no_normal_10k/exports/supersplat/10k/splat.ply`
  - 597,916 Gaussians
  - 141.42 MiB
  - `binary_little_endian 1.0`

Visual inspection target:

- If `splat_r1` improves geometry and does not drift from 2k to 10k, use it as
  the next full-run candidate.
- If `splat_r1` grows fuzzy or unstable but `zbuffer` stays rigid, the one-pixel
  splat is probably adding incorrect near-surface depth around occlusion
  boundaries.
- If both drift, the next ablation should raise depth weight, reduce or freeze
  densification longer, or train from LiDAR seed with a stronger opacity/scale
  prior before considering image enhancement.

## Strong Direct LiDAR Depth, No Densify 20260509_164808

Purpose:

- Test whether the previous direct-depth geometry collapse was caused by RGB
  loss plus densification overwhelming sparse LiDAR depth.
- Keep direct `splat_r1` LiDAR sensor depth, disable normal supervision, disable
  splitting/densification, and increase `depth_lambda` to 20.0.

Run root:

`/home/baobaozi/metacam/outputs/area6a/runs/20260509_164808_lidar_direct_splat_r1_depth_strong_no_densify_no_normal_5k`

Dataset:

- Source:
  `/home/baobaozi/metacam/outputs/area6a/runs/20260509_154258_lidar_seed_direct_splat_r1_depth_no_normal_10k/dataset`
- Frames: 95
- Depth folder: `dataset/sfm_depths_splat_r1`
- Nonzero depth ratio min/median/max: 1.50% / 9.22% / 14.17%
- Zero-depth frames: 0
- No `mono_depth` or `normals_from_pretrain` in this run dataset

Training settings:

- `depth_file_path` direct LiDAR depth
- `depth_loss_type=L1`
- `depth_lambda=20.0`
- `stop_split_at=0`
- `load_normals=False`
- `use_normal_loss=False`
- `use_normal_tv_loss=False`
- `depth_unit_scale_factor=1.0`
- `save_only_latest_checkpoint=False`

Training checks:

- Config:
  `/home/baobaozi/metacam/outputs/area6a/runs/20260509_164808_lidar_direct_splat_r1_depth_strong_no_densify_no_normal_5k/train/5k/area6a_lidar_direct_splat_r1_depth_strong_no_densify_no_normal/dn-splatter/5k/config.yml`
- Log scan found no `nan`, `NaN`, `Traceback`, `Error`, or `Exception`.
- Initial seed points: 281,791
- Training log Gaussian counts:
  - near 1.5k: 117,790
  - near 4.5k: 86,708
- This did not reproduce the million-Gaussian growth from the previous
  splat_r1 direct-depth run.

Exports:

- 2k:
  `/home/baobaozi/metacam/outputs/area6a/runs/20260509_164808_lidar_direct_splat_r1_depth_strong_no_densify_no_normal_5k/exports/supersplat/2k/splat.ply`
  - 113,177 Gaussians
  - 26.77 MiB
  - `binary_little_endian 1.0`
- 5k:
  `/home/baobaozi/metacam/outputs/area6a/runs/20260509_164808_lidar_direct_splat_r1_depth_strong_no_densify_no_normal_5k/exports/supersplat/5k/splat.ply`
  - 84,217 Gaussians
  - 19.92 MiB
  - `binary_little_endian 1.0`

Interpretation target:

- If visual geometry no longer disappears, the previous collapse is mainly a
  densification/RGB interaction.
- If geometry still disappears despite no densification, the next step should
  be a real LiDAR-specific loss change, for example surface plus free-space
  constraints, instead of relying on sparse pixel L1 depth alone.

## Image Enhancement Preview 20260509_171245

Purpose:

- Test conservative image enhancement before rerunning COLMAP or 3DGS.
- Do not overwrite original images.
- Produce visual preview sheets for user inspection.

Run root:

`/home/baobaozi/metacam/outputs/area6a/runs/20260509_171245_image_enhancement_preview`

Input:

`/mnt/data1/baobaozi/metacam/images/by_region/area6a`

Outputs:

- `images_gamma_v1`: 133 enhanced images
- `images_clahe_v1`: 133 enhanced images
- `images_gamma_clahe_v1`: 133 enhanced images
- `preview/gamma_v1_contact_sheet.jpg`
- `preview/clahe_v1_contact_sheet.jpg`
- `preview/gamma_clahe_v1_contact_sheet.jpg`
- `preview/original_vs_<variant>_*.jpg`
- `logs/enhancement_stats.json`

Summary stats:

| variant | gray p50 mean | gray p99 mean | high saturation mean | high saturation max |
| --- | ---: | ---: | ---: | ---: |
| original | 20.92 | 97.95 | 0.000762 | 0.008782 |
| gamma_v1 | 60.77 | 139.53 | 0.000859 | 0.009623 |
| clahe_v1 | 35.53 | 143.07 | 0.000705 | 0.008190 |
| gamma_clahe_v1 | 63.49 | 162.04 | 0.000774 | 0.008818 |

Recommendation:

- Inspect `preview/gamma_clahe_v1_contact_sheet.jpg` first. It provides the
  strongest visibility gain without a large numeric saturation increase.
- If it looks noisy, too contrasty, or color-shifted, use the more conservative
  `gamma_v1` before any COLMAP rerun.
- No COLMAP or training was run in this preview step.

## Enhanced gamma_clahe_v1 COLMAP 20260509_172133

Purpose:

- Test whether the selected enhanced images improve area6a visual SfM.
- Do not overwrite canonical COLMAP.

Run root:

`/home/baobaozi/metacam/outputs/area6a/runs/20260509_172133_enhanced_gamma_clahe_v1_colmap_seq_exhaustive`

Input images:

`/home/baobaozi/metacam/outputs/area6a/runs/20260509_171245_image_enhancement_preview/images_gamma_clahe_v1`

COLMAP commands:

- `feature_extractor` with CUDA, `FeatureExtraction.gpu_index=0,1,2,3,4,5,6,7`,
  `ImageReader.camera_model=OPENCV`, `ImageReader.single_camera=1`
- `sequential_matcher` with overlap 15, quadratic overlap, no loop detection
- `exhaustive_matcher` with block size 50
- `mapper` to run-local `colmap/current/sparse`

Result:

- Registered images: 133 / 133
- Points: 49,893
- Observations: 226,064
- Mean track length: 4.530976
- Mean observations per image: 1699.729323
- Mean reprojection error: 0.739110 px

Comparison note:

- Previous noted area6a baseline: 94 registered images, 42,561 points,
  0.386 px reprojection error.
- Enhanced images substantially improved registration count, but reprojection
  error is higher and mapper emitted many CHOLMOD/Eigen linear solver warnings.
  The sparse point cloud needs visual inspection before using it for DN-Splatter.

Sparse PLY:

`/home/baobaozi/metacam/outputs/area6a/runs/20260509_172133_enhanced_gamma_clahe_v1_colmap_seq_exhaustive/exports/sparse_pc.ply`

## Enhanced gamma_clahe_v1 COLMAP Seq-Only 20260509_174745

Purpose:

- Retry enhanced-image COLMAP with a more conservative matcher after the
  Seq+Exhaustive sparse point cloud was visually wrong.
- Use sequential matching only to avoid false long-range links in repeated
  corridor texture.

Run root:

`/home/baobaozi/metacam/outputs/area6a/runs/20260509_174745_enhanced_gamma_clahe_v1_colmap_seq_only_overlap30`

Input images:

`/home/baobaozi/metacam/outputs/area6a/runs/20260509_171245_image_enhancement_preview/images_gamma_clahe_v1`

COLMAP commands:

- `feature_extractor` with CUDA, `FeatureExtraction.gpu_index=0,1,2,4,5,6,7`,
  `ImageReader.camera_model=OPENCV`, `ImageReader.single_camera=1`
- `sequential_matcher` with overlap 30, quadratic overlap, no loop detection
- No `exhaustive_matcher`
- `mapper` to run-local `colmap/current/sparse`

Result:

- Registered images: 125 / 133
- Points: 58,623
- Observations: 253,409
- Mean track length: 4.322689
- Mean observations per image: 2027.272000
- Mean reprojection error: 0.602827 px

Comparison:

- Previous noted area6a baseline: 94 registered images, 42,561 points,
  0.386 px reprojection error.
- Enhanced Seq+Exhaustive: 133 registered images, 49,893 points,
  0.739 px reprojection error, but visually wrong sparse geometry.
- Enhanced Seq-only trades 8 images for fewer false long-range constraints,
  more points, and lower reprojection error than Seq+Exhaustive.

Sparse PLY:

`/home/baobaozi/metacam/outputs/area6a/runs/20260509_174745_enhanced_gamma_clahe_v1_colmap_seq_only_overlap30/exports/sparse_pc.ply`
