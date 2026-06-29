# Area1 Clean GPU COLMAP + Depth/Normal DN-Splatter

Date: 2026-05-08

Update 2026-05-09: area1 artifacts were migrated into the unified output layout under `/home/baobaozi/metacam/outputs/area1`. Current COLMAP, datasets, checkpoints, and SuperSplat PLY paths are indexed in `/home/baobaozi/metacam/outputs/area1/README.md`.

## Summary

Rebuilt area1 from raw images without LiDAR. The pipeline completed end to end:

- GPU SIFT COLMAP rerun from `/mnt/data1/baobaozi/metacam/images/by_region/area1`
- canonical area1 COLMAP replaced after staging validation
- fresh Nerfstudio/DN-Splatter dataset generated
- SfM depth, ZoeDepth aligned monocular depth, and Omnidata normals generated
- DN-Splatter depth + normal training completed for both 2k smoke and 30k full runs

## COLMAP

COLMAP executable:

`/home/baobaozi/.pixi/bin/colmap-cuda`

Version:

`COLMAP 4.0.4 ... with CUDA`

Important note: SIFT extraction and exhaustive matching ran on GPU. Bundle adjustment printed a warning that Ceres was compiled without cuDSS and fell back to CPU sparse solvers.

Input images:

`/mnt/data1/baobaozi/metacam/images/by_region/area1`

Image count:

`215`

Final canonical path:

`/mnt/data1/baobaozi/metacam/colmap/by_region/area1/canonical/colmap`

Backup of old canonical:

`/mnt/data1/baobaozi/metacam/colmap/by_region/area1/canonical/colmap_backup_pre_rerun_20260508_165857`

New COLMAP stats:

- registered images: `214 / 215`
- points: `135791`
- observations: `880896`
- mean track length: `6.487146`
- mean observations per image: `4116.336449`
- mean reprojection error: `0.434340 px`

Old canonical backup stats:

- registered images: `209`
- points: `127202`
- observations: `824481`
- mean track length: `6.481667`
- mean observations per image: `3944.885167`
- mean reprojection error: `0.541259 px`

So the clean rerun registered 5 more images, produced 8,589 more points, and reduced mean reprojection error by about 0.107 px.

## Dataset

Fresh dataset path:

`/mnt/data1/baobaozi/metacam/3dgs/work/100MSDCF_3_split_dn/outputs/area1_colmap_rerun_depth_normal_dn`

Generated assets:

- `transforms.json`: `214` frames
- `images/`: `215` files
- `sparse_pc.ply`: generated
- `sfm_depths/*.npy`: `214`
- `mono_depth/*_aligned.npy`: `214`
- `normals_from_pretrain/*.png`: `214`
- `normals_from_pretrain/*.npy`: `214`

Depth alignment notes:

- one batch reported average depth alignment error `0.209221` and was labeled `bad` by the script
- later batches reported `0.179174` and `0.062511`, labeled good
- no LiDAR seed or LiDAR depth was used

Omnidata checkpoint note:

The repository download task failed via Zenodo/wget due to networking/DNS behavior but printed a false success. The checkpoint was downloaded successfully from the HuggingFace mirror `clay3d/omnidata` to:

`/home/baobaozi/metacam/3dgs/dn_splatter/omnidata_ckpt/omnidata_dpt_normal_v2.ckpt`

## Training

Depth + normal flags were enabled:

- `--pipeline.model.use-depth-loss True`
- `--pipeline.model.depth-loss-type EdgeAwareLogL1`
- `--pipeline.model.depth-lambda 0.2`
- `--pipeline.model.use-normal-loss True`
- `--pipeline.model.use-normal-tv-loss True`
- `--pipeline.model.normal-supervision mono`
- `normal-nerfstudio --normal-format omnidata --depth-unit-scale-factor 1.0`

2k smoke run:

`/home/baobaozi/metacam/runs/dn_splatter/area1_colmap_rerun_depth_normal_2k/unnamed/dn-splatter/2026-05-08_171647`

Checkpoint:

`nerfstudio_models/step-000001999.ckpt`

30k full run:

`/home/baobaozi/metacam/runs/dn_splatter/area1_colmap_rerun_depth_normal/unnamed/dn-splatter/2026-05-08_171908`

Checkpoint:

`nerfstudio_models/step-000029999.ckpt`

The full run used one GPU. DN-Splatter/nerfstudio does not automatically use all 8 RTX 4090 GPUs for a single scene with the command used here.

## Current Status

Completed. The clean area1 pure-vision depth+normal route is valid and produces a final checkpoint.
