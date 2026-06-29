# area6d_seqfix Sparse LiDAR Depth-Only Experiment - 2026-05-08

## Code changes
- Fixed `DNRegularization` so `depth_lambda` multiplies depth loss instead of producing `(1 + depth_lambda) * loss`.
- Fixed `DNRegularization` so `normal_lambda` multiplies normal loss, and `DNSplatterModel` propagates `normal_lambda` into the regularization strategy.
- Added zero/empty depth safeguards: if `gt_depth` is missing or no pixels pass `gt_depth > depth_tolerance`, depth regularization returns `0`.

## Dataset
- Experiment dataset: `/home/baobaozi/metacam/3dgs/work/100MSDCF_3_split_dn/outputs/area6d_seqfix_lidar_sparse_depth_dn`
- Control script: `/home/baobaozi/metacam/codex_work/scripts/run_area6d_seqfix_sparse_lidar_depth.sh`
- `transforms.json` points to `lidar_seed_in_colmap_frame.ply` and each frame has `depth_file_path: sfm_depths/<image_stem>.npy`.
- LiDAR projection uses `pixel_cell_size=1`.
- Sparse depth validation: 88 frames, nonzero pixels min/median/max/mean = `2654 / 28064.5 / 67857 / 29539.44`.

## Runs
- Sparse LiDAR depth-only 2k:
  `/home/baobaozi/metacam/3dgs/dn_splatter/outputs/area6d_seqfix_lidar_sparse_depth_only_2k/unnamed/dn-splatter/2026-05-08_024334`
- LiDAR seed-only 2k baseline:
  `/home/baobaozi/metacam/3dgs/dn_splatter/outputs/area6d_seqfix_lidar_seed_only_2k/unnamed/dn-splatter/2026-05-08_024744`

## Exported PLY
- Sparse depth-only binary saved frame:
  `/home/baobaozi/metacam/3dgs/work/100MSDCF_3_final_lidar_world/final_results/area6/area6d_seqfix/gaussian_ply/area6d_seqfix_lidar_sparse_depth_only_2k_saved_frame_gaussians_binary.ply`
- Sparse depth-only binary LiDAR world:
  `/home/baobaozi/metacam/3dgs/work/100MSDCF_3_final_lidar_world/final_results/area6/area6d_seqfix/gaussian_ply/area6d_seqfix_lidar_sparse_depth_only_2k_lidar_world_gaussians_binary.ply`
- Seed-only binary saved frame:
  `/home/baobaozi/metacam/3dgs/work/100MSDCF_3_final_lidar_world/final_results/area6/area6d_seqfix/gaussian_ply/area6d_seqfix_lidar_seed_only_2k_saved_frame_gaussians_binary.ply`
- Seed-only binary LiDAR world:
  `/home/baobaozi/metacam/3dgs/work/100MSDCF_3_final_lidar_world/final_results/area6/area6d_seqfix/gaussian_ply/area6d_seqfix_lidar_seed_only_2k_lidar_world_gaussians_binary.ply`

## PLY checks
- Sparse depth-only binary PLYs: `binary_little_endian 1.0`, vertex count `247683`.
- Seed-only binary PLYs: `binary_little_endian 1.0`, vertex count `291462`.
