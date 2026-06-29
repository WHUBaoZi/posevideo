# DN-Splatter 输出索引

本文档只保留当前仍有参考价值、且目录实际仍然存在的结果。

---

## 1. area1 重点结果

这三组是当前 `area1` 最关键的实验结果。

| 类别 | 说明 | 结果目录 | Checkpoint |
|---|---|---|---|
| 纯视觉 | `area1` 纯视觉 baseline，COLMAP sparse 初始化，mono depth + visual normal | `/home/baobaozi/metacam/3dgs/dn_splatter/outputs/unnamed/dn-splatter/2026-04-22_155734` | `step-000029999.ckpt` |
| 仅 LiDAR 初始化 | 高质量 `ershi1` LiDAR 仅用于 seed，深度和法线仍走视觉 | `/home/baobaozi/metacam/3dgs/dn_splatter/outputs/area1_lidar_seed/unnamed/dn-splatter/2026-04-24_105510` | `step-000029999.ckpt` |
| LiDAR 初始化 + LiDAR 深度优化 | 高质量 `ershi1` LiDAR 作为 seed，并用 LiDAR 投影 `sfm_depths` 校正 mono depth；当前保留结果的法线仍为纯视觉法线 | `/home/baobaozi/metacam/3dgs/dn_splatter/outputs/area1_lidar_seed_depth/unnamed/dn-splatter/2026-04-24_163955` | `step-000029999.ckpt` |

---

## 2. 仍保留的其他训练结果

这些结果当前没有作为 `area1` 最终主对比项，但目录仍保留。

| 结果目录 | 说明 |
|---|---|
| `/home/baobaozi/metacam/3dgs/dn_splatter/outputs/unnamed/dn-splatter/2026-04-21_191859` | `area2a` 纯视觉 baseline |
| `/home/baobaozi/metacam/3dgs/dn_splatter/outputs/area6a_visual/unnamed/dn-splatter/2026-05-02_020820` | `area6a` 纯视觉 baseline，按统一日志流程重跑完成 |

---

## 3. area1 数据目录

area1 当前保留的三套核心数据目录：

| 数据目录 | 用途 |
|---|---|
| `/home/baobaozi/metacam/3dgs/work/100MSDCF_3_split_dn/outputs/area1_dn` | 纯视觉基础数据 |
| `/home/baobaozi/metacam/3dgs/work/100MSDCF_3_split_dn/outputs/area1_dn_lidar_seed` | 仅 LiDAR 初始化版数据 |
| `/home/baobaozi/metacam/3dgs/work/100MSDCF_3_split_dn/outputs/area1_dn_lidar_seed_depth` | LiDAR 初始化 + LiDAR 深度优化版数据 |

---

## 4. 其他分区基础目录

这些目录保留作为后续分区推进的基础数据：

| 数据目录 | 说明 |
|---|---|
| `/home/baobaozi/metacam/3dgs/work/100MSDCF_3_split_dn/outputs/area2a_dn` | `area2` 前半部分基础数据 |
| `/home/baobaozi/metacam/3dgs/work/100MSDCF_3_split_dn/outputs/area2b_dn` | `area2` 后半部分基础数据 |
| `/home/baobaozi/metacam/3dgs/work/100MSDCF_3_split_dn/outputs/area3_dn` | `area3` 基础数据 |

---

## 5. LiDAR world 导出结果

当前 `area1` 保留的 LiDAR world / Blender 导出目录：

| 导出目录 | 说明 |
|---|---|
| `/home/baobaozi/metacam/3dgs/work/100MSDCF_3_final_lidar_world/exports/area1/area1_lidar_seed_depth_gaussian_ply` | Blender 插件可读的 Gaussian `.ply`，包含 saved frame 与 LiDAR world 两份 |
| `/home/baobaozi/metacam/3dgs/work/100MSDCF_3_final_lidar_world/exports/area1/area1_lidar_seed_depth_compare` | 成功版 LiDAR-depth 结果与输入 sparse 的对比导出 |
| `/home/baobaozi/metacam/3dgs/work/100MSDCF_3_final_lidar_world/exports/area1/area1_visual_compare` | 纯视觉 baseline 与输入 sparse 的对比导出 |

---

## 6. 查看命令

纯视觉 baseline：

```bash
cd /home/baobaozi/metacam/3dgs/dn_splatter

PYTHONNOUSERSITE=1 /home/baobaozi/.pixi/bin/pixi run \
  ns-viewer \
  --load-config /home/baobaozi/metacam/3dgs/dn_splatter/outputs/unnamed/dn-splatter/2026-04-22_155734/config.yml
```

仅 LiDAR 初始化：

```bash
cd /home/baobaozi/metacam/3dgs/dn_splatter

PYTHONNOUSERSITE=1 /home/baobaozi/.pixi/bin/pixi run \
  --manifest-path /home/baobaozi/metacam/3dgs/dn_splatter/pixi.toml \
  ns-viewer \
  --load-config /home/baobaozi/metacam/3dgs/dn_splatter/outputs/area1_lidar_seed/unnamed/dn-splatter/2026-04-24_105510/config.yml
```

LiDAR 初始化 + LiDAR 深度优化：

```bash
cd /home/baobaozi/metacam/3dgs/dn_splatter

PYTHONNOUSERSITE=1 /home/baobaozi/.pixi/bin/pixi run \
  --manifest-path /home/baobaozi/metacam/3dgs/dn_splatter/pixi.toml \
  ns-viewer \
  --load-config /home/baobaozi/metacam/3dgs/dn_splatter/outputs/area1_lidar_seed_depth/unnamed/dn-splatter/2026-04-24_163955/config.yml
```

`area6a` 纯视觉：

```bash
cd /home/baobaozi/metacam/3dgs/dn_splatter

PYTHONNOUSERSITE=1 /home/baobaozi/.pixi/bin/pixi run \
  --manifest-path /home/baobaozi/metacam/3dgs/dn_splatter/pixi.toml \
  ns-viewer \
  --load-config /home/baobaozi/metacam/3dgs/dn_splatter/outputs/area6a_visual/unnamed/dn-splatter/2026-05-02_020820/config.yml
```
