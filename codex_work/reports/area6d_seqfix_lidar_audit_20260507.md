# area6d_seqfix LiDAR Pipeline Audit

Date: 2026-05-07

## What Was Fixed

- `align_depth.py` no longer hard-codes the alignment mask to `0.1m < depth < 10.0m`.
- area6d runs now use `--max-align-depth 80.0`, which keeps the actual LiDAR depth range.
- `align_depth.py` writes `mono_depth/alignment_summary.json` and fails if a frame has too few valid alignment points.
- `prepare_lidar_seed_for_dn.py` now uses the same OpenGL-to-OpenCV camera convention as `lidar_ply_to_sfm_depths.py`.
- The controlled run script lives in `codex_work/scripts/run_area6d_seqfix_lidar_full.sh`.
- Temporary/diagnostic scripts were moved out of `scripts/dn_splatter/` and documented in `codex_work/archive/MANIFEST.md`.

## Current area6d Stats

- `Lidar.ply`: regenerated from raw `area6d_lidar.ply` with `area6d_seqfix_lidar_to_sparse_validated.json`, 457,082 points.
- `lidar_seed_in_colmap_frame.ply`: 17,263 kept points after visibility filtering.
- `transforms.json`: `ply_file_path` is `lidar_seed_in_colmap_frame.ply`.
- `sfm_depths`: 88 frames, zero frames = 0, nonzero pixels min/median/max = 984 / 4696.5 / 5184.
- LiDAR depth median range: 4.93m to 18.64m, median over frames = 13.48m.
- aligned depth: 88 frames, zero frames = 0.
- aligned depth median range: 4.80m to 19.70m, median over frames = 14.07m.
- normals: 88 PNG files, sampled files are non-empty.
- alignment MSE mean/median: 20.81 / 13.57. This is much better than all-zero frames but still indicates imperfect mono-to-LiDAR linear alignment.

## area1 Reference Stats

- `sfm_depths`: 209 frames, zero frames = 0, nonzero pixels min/median/max = 1593 / 5038 / 5191.
- LiDAR depth median range: 0.99m to 2.76m, median over frames = 1.86m.
- aligned depth: 209 frames, zero frames = 0.
- aligned depth median range: 0.65m to 2.82m, median over frames = 1.85m.
- normals: 209 PNG files.

## Smoke Training

- Smoke output: `3dgs/dn_splatter/outputs/area6d_seqfix_lidar_smoke/unnamed/dn-splatter/2026-05-07_191401/`.
- `depth_unit_scale_factor` was explicitly set to `1.0` because aligned `.npy` depths are already meter-scale.
- Training loaded 17,263 initial seed points.
- Training found aligned `.npy` depths and normals.
- 20-iteration smoke completed successfully and saved `step-000000019.ckpt`.

## Full Training And Export

- Full fixed run: `3dgs/dn_splatter/outputs/area6d_seqfix_lidar_full_fixed/unnamed/dn-splatter/2026-05-07_191520/`.
- Config confirms `max_num_iterations: 30000` and `depth_unit_scale_factor: 1.0`.
- Final checkpoint: `nerfstudio_models/step-000029999.ckpt`.
- Exported Gaussian count: 1,048,003.
- Binary saved-frame PLY: `final_results/area6/area6d_seqfix/gaussian_ply/area6d_seqfix_lidar_full_fixed_saved_frame_gaussians_binary.ply`.
- Binary LiDAR-world PLY: `final_results/area6/area6d_seqfix/gaussian_ply/area6d_seqfix_lidar_full_fixed_lidar_world_gaussians_binary.ply`.
