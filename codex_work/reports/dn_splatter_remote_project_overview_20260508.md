# DN-Splatter 远端项目概况 - 2026-05-08

这份文档给远端 `zhjserver` 上的 Codex/人工操作使用。开始处理 DN-Splatter 相关任务前，先读本文件和同目录下的历史报告，避免重复试错。

## 服务器与入口

- SSH host：`zhjserver`
- 账号：`baobaozi`
- 主目录：`/home/baobaozi/metacam`
- DN-Splatter 代码：`/home/baobaozi/metacam/3dgs/dn_splatter`
- 数据与实验数据：`/home/baobaozi/metacam/3dgs/work/100MSDCF_3_split_dn/outputs`
- 训练输出统一放：`/home/baobaozi/metacam/runs`
- PLY 导出统一放：`/home/baobaozi/metacam/exports` 或项目指定的 `gaussian_ply`
- Codex 临时脚本、报告、控制脚本统一放：`/home/baobaozi/metacam/codex_work`

不要再把正式工作放到 `/home/user/metacam`。该路径以前传过少量文件，但不是当前主路径。

## 远端环境

- 系统：Ubuntu 22.04.5
- GPU：8 张 NVIDIA GeForce RTX 4090
- 驱动：580.126.09
- 系统 CUDA：12.4
- pixi：`/home/baobaozi/.pixi/bin/pixi`
- DN-Splatter pixi 环境：`/home/baobaozi/metacam/3dgs/dn_splatter/.pixi/envs/default`
- PyTorch：2.2.2，CUDA 11.8，可见 8 张 GPU

运行 DN-Splatter 时使用：

```bash
cd /home/baobaozi/metacam/3dgs/dn_splatter
env PYTHONNOUSERSITE=1 /home/baobaozi/.pixi/bin/pixi run --manifest-path pixi.toml python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"
```

`gsplat` 在服务器上需要 pixi 环境内的 CUDA 11.8。控制脚本已导出：

```bash
CUDA_HOME=/home/baobaozi/metacam/3dgs/dn_splatter/.pixi/envs/default
PATH=$CUDA_HOME/bin:$PATH
LD_LIBRARY_PATH=$CUDA_HOME/lib:$LD_LIBRARY_PATH
```

如果新 shell 里再次出现 `gsplat: No CUDA toolkit found` 或 `_C is None`，先检查上述变量，再触发一次 `gsplat` 后端导入。

## 代理与联网

本机 SSH 配置通过 `RemoteForward` 给服务器提供代理：

```sshconfig
Host zhjserver
  RemoteForward 9999 127.0.0.1:7890
```

服务器终端里使用：

```bash
vpn
curl -I https://github.com
curl -I https://huggingface.co
```

Git 和 VS Code Remote 已配置为 `http://127.0.0.1:9999`。完整说明见：

```bash
/home/baobaozi/metacam/codex_work/reports/zhjserver_reverse_proxy_guide.md
```

如果 VS Code 插件联网失败，执行 `Remote-SSH: Kill VS Code Server on Host...` 后重连 `zhjserver`。

## 当前 DN-Splatter 代码状态

本地修改已经同步到远端代码目录，关键点：

- `DNRegularization` 中 `depth_lambda` 已真正乘到 depth loss 上。
- `normal_lambda` 已真正乘到 normal loss 上，并由 `DNSplatterModel` 传入 regularization strategy。
- 当 `gt_depth` 缺失或有效 mask 为空时，depth regularization 返回 0，避免 NaN。
- LiDAR 稀疏深度投影工具仍在正常路径：
  `/home/baobaozi/metacam/scripts/dn_splatter/lidar_ply_to_sfm_depths.py`
- 新的一次性控制脚本在：
  `/home/baobaozi/metacam/codex_work/scripts/run_area6d_seqfix_sparse_lidar_depth.sh`

所有新的一次性脚本默认继续放 `codex_work/scripts/`，不要污染正常 `scripts/dn_splatter/`。

## 当前 area6d 数据与实验

主实验数据目录：

```bash
/home/baobaozi/metacam/3dgs/work/100MSDCF_3_split_dn/outputs/area6d_seqfix_lidar_sparse_depth_dn
```

已知状态：

- `transforms.json` 的 `ply_file_path` 指向 `lidar_seed_in_colmap_frame.ply`
- 88 帧都有 `depth_file_path: sfm_depths/<image_stem>.npy`
- 稀疏 LiDAR 投影使用 `pixel_cell_size=1`
- 稀疏 depth 非零像素统计：88 帧，min/median/max/mean = `2654 / 28064.5 / 67857 / 29539.44`
- 用户目视判断：此前 dense aligned depth + normal 版本效果很差；sparse depth-only 和 seed-only 2k 也不理想，后续需要继续诊断算法链路，不要默认当前实验已经解决质量问题。

详细记录见：

```bash
/home/baobaozi/metacam/codex_work/reports/area6d_seqfix_lidar_audit_20260507.md
/home/baobaozi/metacam/codex_work/reports/area6d_seqfix_sparse_lidar_depth_20260508.md
```

## 已验证的远端 smoke

服务器上 20 iter 冒烟训练已跑通：

```bash
cd /home/baobaozi/metacam
MAX_ITERS=20 \
SKIP_PREPROCESS=1 \
TRAIN_ROOT=/home/baobaozi/metacam/runs/dn_splatter/area6d_seqfix_lidar_sparse_depth_only_smoke \
codex_work/scripts/run_area6d_seqfix_sparse_lidar_depth.sh
```

成功输出：

```bash
/home/baobaozi/metacam/runs/dn_splatter/area6d_seqfix_lidar_sparse_depth_only_smoke/unnamed/dn-splatter/2026-05-08_111316/nerfstudio_models/step-000000019.ckpt
```

## 常用命令

检查环境：

```bash
ssh zhjserver
cd /home/baobaozi/metacam/3dgs/dn_splatter
env PYTHONNOUSERSITE=1 /home/baobaozi/.pixi/bin/pixi run --manifest-path pixi.toml python - <<'PY'
import torch
print(torch.__version__)
print(torch.cuda.is_available(), torch.cuda.device_count())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
PY
```

跑 sparse LiDAR depth-only 短训：

```bash
cd /home/baobaozi/metacam
MAX_ITERS=2000 \
SKIP_PREPROCESS=1 \
TRAIN_ROOT=/home/baobaozi/metacam/runs/dn_splatter/area6d_seqfix_lidar_sparse_depth_only_2k \
codex_work/scripts/run_area6d_seqfix_sparse_lidar_depth.sh
```

预处理重建 sparse depth-only 数据：

```bash
cd /home/baobaozi/metacam
PREPROCESS_ONLY=1 \
codex_work/scripts/run_area6d_seqfix_sparse_lidar_depth.sh
```

## 给远端 Codex 的操作约定

- 先读本文件，再读同目录下的 area6d 报告和代理指南。
- 不要删除旧训练结果和旧 PLY，除非用户明确要求。
- 不要回到旧的 `area6d_dn` 或旧 `area6d - 可以尝试lidar优化` 作为主线。
- 不要把 Codex 临时脚本放进正常 `scripts/dn_splatter/`。
- 训练输出优先写到 `/home/baobaozi/metacam/runs`。
- PLY 导出优先写到 `/home/baobaozi/metacam/exports` 或任务指定的结果目录。
- 如果发现代码、数据、训练质量和本文档不一致，先写新的审计报告到 `codex_work/reports/`，再修改流程。
