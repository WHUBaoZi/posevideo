# Area1 Old Pure-Vision Baseline Reproduction - 2026-05-08

Update 2026-05-09: area1 artifacts were migrated into the unified output layout under `/home/baobaozi/metacam/outputs/area1`. The old `/home/baobaozi/metacam/runs`, `/home/baobaozi/metacam/outputs/unnamed`, `/home/baobaozi/metacam/temp/2026-04-22_155734`, and old area1 dataset paths were removed. Use `/home/baobaozi/metacam/outputs/area1/README.md` and `/home/baobaozi/metacam/outputs/area1/manifest.json` as the current path index.

## Goal

Reproduce the older good area1 pure-vision DN-Splatter setup and compare it against the new GPU COLMAP rerun result, without modifying DN-Splatter core code. The purpose was to separate code-change risk from dataset / scale / training-parameter effects.

## Code Check

The local `3dgs/dn_splatter` directory is not a git checkout, so I compared key files against upstream `maturk/dn-splatter` raw files. These core files matched upstream:

- `dn_splatter/regularization_strategy.py`
- `dn_splatter/dn_model.py`
- `dn_splatter/data/normal_nerfstudio.py`
- `dn_splatter/scripts/align_depth.py`
- `dn_splatter/scripts/normals_from_pretrain.py`

Local non-core differences remain in environment / compatibility files, notably `pixi.toml` and `dn_datamanager.py`, but the depth / normal model and preprocessing logic did not show evidence of Codex-mutated behavior.

## Reference Config Difference

Old good reference:

- Config: `/home/baobaozi/metacam/temp/2026-04-22_155734/config.yml`
- Checkpoint: `/home/baobaozi/metacam/temp/2026-04-22_155734/nerfstudio_models/step-000029999.ckpt`
- Dataset: `/home/baobaozi/metacam/3dgs/work/100MSDCF_3_split_dn/outputs/area1_dn`
- `depth_lambda: 0.05`
- `depth_unit_scale_factor: 0.001`
- `normal_supervision: mono`
- `normal_format: omnidata`
- Final gaussians: `1,092,465`

New rerun result:

- Config: `/home/baobaozi/metacam/runs/dn_splatter/area1_colmap_rerun_depth_normal/unnamed/dn-splatter/2026-05-08_171908/config.yml`
- Dataset: `/mnt/data1/baobaozi/metacam/3dgs/work/100MSDCF_3_split_dn/outputs/area1_colmap_rerun_depth_normal_dn`
- `depth_lambda: 0.2`
- `depth_unit_scale_factor: 1.0`
- `normal_supervision: mono`
- `normal_format: omnidata`
- Final gaussians: `820,523`

The old and new runs were therefore not equivalent: both depth scale and depth loss weight changed, and the COLMAP/dataset changed.

## Dataset Reconstruction

The original `area1_dn` dataset path was missing, so I rebuilt it at the original path:

`/home/baobaozi/metacam/3dgs/work/100MSDCF_3_split_dn/outputs/area1_dn`

Inputs:

- Images: `/mnt/data1/baobaozi/metacam/3dgs/work/100MSDCF_3_final_lidar_world/datasets/area1/area1_dn_lidar_world_base/images`
- Old COLMAP backup: `/mnt/data1/baobaozi/metacam/colmap/by_region/area1/canonical/colmap_backup_pre_rerun_20260508_165857`

Old COLMAP backup stats:

- Registered images: `209`
- Points: `127,202`
- Observations: `824,481`
- Mean reprojection error: `0.541259 px`

New rerun COLMAP stats:

- Registered images: `214`
- Points: `135,791`
- Observations: `880,896`
- Mean reprojection error: `0.434340 px`

Dataset counts:

| Dataset | Frames | Images | SFM depths | Mono depth npy | Normals | sparse_pc.ply |
|---|---:|---:|---:|---:|---:|---|
| old rebuilt `area1_dn` | 209 | 210 | 209 | 419 | 209 | yes |
| new rerun | 214 | 215 | 214 | 429 | 214 | yes |

Depth alignment was noticeably cleaner on the rebuilt old dataset:

- Old rebuilt batches: `0.033077`, `0.024230`, `0.012346`
- New rerun batches observed earlier: `0.209221` bad, `0.179174`, `0.062511`

This points strongly toward dataset / depth-alignment behavior, not only code mutation.

## Training Runs

A: new COLMAP dataset + old parameters, 2k smoke:

- Output: `/home/baobaozi/metacam/runs/dn_splatter/area1_ab_new_colmap_old_params_2k/unnamed/dn-splatter/2026-05-08_204812`
- Checkpoint: `nerfstudio_models/step-000001999.ckpt`
- Seed points: `135,791`
- Gaussians: `668,904`
- Eval loss: `0.6605`
- No NaN observed.

B: rebuilt old dataset + old parameters, 2k smoke:

- Output: `/home/baobaozi/metacam/runs/dn_splatter/area1_ab_old_rebuilt_old_params_2k/unnamed/dn-splatter/2026-05-08_205022`
- Checkpoint: `nerfstudio_models/step-000001999.ckpt`
- Seed points: `127,202`
- Gaussians: `590,199`
- Eval loss: `0.4576`
- No NaN observed.

B full: rebuilt old dataset + old parameters, 30k:

- Output: `/home/baobaozi/metacam/runs/dn_splatter/area1_ab_old_rebuilt_old_params_full/unnamed/dn-splatter/2026-05-08_205220`
- Checkpoint: `nerfstudio_models/step-000029999.ckpt`
- Gaussians: `987,265`
- Final eval loss: `0.0483`
- No NaN observed.

The 2k A/B smoke already favored the rebuilt old dataset. The 30k B run also recovers a Gaussian count much closer to the old good reference than the new rerun.

## SuperSplat Exports

All exported PLY files were verified as `format binary_little_endian 1.0`.

| Export | Path | Vertices | Size |
|---|---|---:|---:|
| Old reference | `/home/baobaozi/metacam/runs/dn_splatter/area1_ab_exports/old_reference_20260422/splat.ply` | 1,092,465 | 270,932,852 bytes |
| New rerun full | `/home/baobaozi/metacam/runs/dn_splatter/area1_colmap_rerun_depth_normal/exports/supersplat/splat.ply` | 820,523 | 203,491,235 bytes |
| A new COLMAP old params 2k | `/home/baobaozi/metacam/runs/dn_splatter/area1_ab_exports/A_new_colmap_old_params_2k/splat.ply` | 668,904 | 165,889,723 bytes |
| B old rebuilt old params 2k | `/home/baobaozi/metacam/runs/dn_splatter/area1_ab_exports/B_old_rebuilt_old_params_2k/splat.ply` | 590,199 | 146,370,883 bytes |
| B old rebuilt old params full | `/home/baobaozi/metacam/runs/dn_splatter/area1_ab_exports/B_old_rebuilt_old_params_full/splat.ply` | 987,265 | 244,843,251 bytes |

Note: exporting the old reference required a compatibility symlink because its config uses a relative `outputs/unnamed/dn-splatter/2026-04-22_155734` checkpoint path:

`/home/baobaozi/metacam/outputs/unnamed/dn-splatter/2026-04-22_155734 -> /home/baobaozi/metacam/temp/2026-04-22_155734`

## Conclusion

The current evidence does not support "DN-Splatter core code was broken" as the primary cause. The more likely cause is the combination of changed dataset/COLMAP, changed depth unit scale, and changed depth weight. The rebuilt old dataset with the old parameters immediately gave better 2k behavior than the new COLMAP dataset with the same old parameters, and its 30k run moved much closer to the old good reference.

Recommended next visual check:

1. Compare `old_reference_20260422/splat.ply` vs `B_old_rebuilt_old_params_full/splat.ply` in SuperSplat.
2. If B full is close to the old good result, treat the old 209-frame COLMAP + `depth_unit_scale_factor=0.001` + `depth_lambda=0.05` as the visual baseline.
3. Debug the new 214-frame rerun through depth alignment / frame differences before touching DN-Splatter model code.
