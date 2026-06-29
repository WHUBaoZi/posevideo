# MetaCam Phone Pose + 3DGS Commands

## Complete PoseVideo Pipeline

Run raw PoseVideo data through keyframe extraction, COLMAP refinement, and
Splatfacto, then export a fixed-path PLY:

```bash
GPU=4 FORCE=1 scripts/run_posevideo_3dgs.sh \
  /path/to/PoseVideo_YYYYMMDD_HHMMSS \
  /path/to/output_root
```

The second path is optional. Without it, output defaults to:

```text
<capture>/outputs/posevideo_3dgs/
```

Final output:

```text
<output_root>/splatfacto_splat.ply
```

Common parameters:

```text
GPU=0                           training GPU
COLMAP_NUM_THREADS=16           CPU SIFT threads; limits 4K memory usage
SPLATFACTO_ITERATIONS=30000     training iterations
FORCE=1                         rebuild enabled stages
SKIP_PREPARE=1                  reuse extracted dataset
SKIP_COLMAP=1                   reuse COLMAP result
SKIP_TRAIN=1                    stop after COLMAP validation
PREPARED_DATASET=/path          override extracted dataset path
COLMAP_OUTPUT=/path             override COLMAP output path
SPLATFACTO_OUTPUT=/path         override training output path
FINAL_PLY=/path/result.ply      override final PLY link path
```

```bash
cd /home/baobaozi/metacam
export ARCORE_DATASET="/home/baobaozi/metacam/AndoridData/ARCoreCapture_20260616_153940"
```

## 1. PoseFrame

Build the ARCore high-resolution capture app:

```bash
cd /home/baobaozi/metacam/android/poseframe
export ANDROID_HOME="$HOME/Android/Sdk"
export ANDROID_SDK_ROOT="$ANDROID_HOME"
"$HOME/.local/gradle/gradle-8.10.2/bin/gradle" assembleDebug
```

APK:

```text
android/poseframe/app/build/outputs/apk/debug/app-debug.apk
```

The app writes:

```text
PoseFrame_YYYYMMDD_HHMMSS/
  images/*.jpg
  transforms.json
  metadata.json
  capture_report.json
```

Use the default `Auto keyframe` mode for normal captures. The app selects the
highest synchronized ARCore CPU image stream and saves image, pose, timestamp,
and intrinsics from the same ARCore Frame. Manual `1fps`, `2fps`, and `5fps`
remain available for controlled tests.

## 2. PoseVideo

PoseVideo is the experimental `ARCore VIO + Camera2 4K continuous video`
route. It has a different application ID and can be installed beside
PoseFrame.

```bash
cd /home/baobaozi/metacam/android/posevideo
export ANDROID_HOME="$HOME/Android/Sdk"
export ANDROID_SDK_ROOT="$ANDROID_HOME"
"$HOME/.local/gradle/gradle-8.10.2/bin/gradle" assembleDebug
```

APK:

```text
android/posevideo/app/build/outputs/apk/debug/app-debug.apk
```

PoseVideo output:

```text
PoseVideo_YYYYMMDD_HHMMSS/
  video/camera2_4k.mp4
  arcore_poses.jsonl
  camera_frames.jsonl
  video_frames.jsonl
  session.json
  capture_report.json
```

PoseVideo waits for AE/AWB convergence, confirms both locks for eight Camera2
frames, and only then starts the MP4 segment. `camera_frames.jsonl` records the
lock state, white-balance gains, color transform, focus distance, and tone-map
mode. A lock timeout cancels capture instead of saving color-drifting data.

Prepare a PoseVideo dataset:

```bash
export POSEVIDEO_CAPTURE="/path/to/PoseVideo_YYYYMMDD_HHMMSS"
FORCE=1 scripts/run_posevideo_prepare.sh "$POSEVIDEO_CAPTURE"
export ARCORE_DATASET="$POSEVIDEO_CAPTURE/outputs/posevideo_dataset"
```

Parameters:

```text
POSEVIDEO_OUTPUT=...           override prepared dataset directory
MIN_TRANSLATION_M=0.03         keyframe translation threshold
MIN_ROTATION_DEG=3             keyframe rotation threshold
MAX_INTERVAL_SEC=0.5           longest gap between selected keyframes
SHARPNESS_WINDOW_SEC=0.1       sharp-frame search window
MAX_POSE_GAP_SEC=0.1           largest ARCore interpolation bracket
MAX_CAMERA_DELTA_SEC=0.02      largest codec/Camera2 timestamp association
MAX_POSE_STEP_TRANSLATION_M=0.35  detect and stitch ARCore relocalization jumps
MAX_POSE_STEP_ROTATION_DEG=18     detect and stitch ARCore relocalization jumps
FORCE=1                        rebuild output
```

## 3. Check Prepared Dataset

```bash
python3 scripts/metacam/check_capture_dataset.py "$ARCORE_DATASET"
```

Expected:

```text
image sizes: device-supported synchronized CPU resolution
image/transforms/metadata frame counts match
ARCore pose timestamps keep updating across the capture
pose/image timestamps agree
selected ARCore CPU/GPU/FPS config is reported
skip reasons and saved-frame motion are reported when available
no ERROR lines
```

## 4. COLMAP Pose Refinement

```bash
FORCE=1 scripts/run_arcore_colmap.sh "$ARCORE_DATASET"
```

Parameters:

```text
ARCORE_COLMAP_OUTPUT=...        override output directory
CAMERA_MODEL=OPENCV             OPENCV or PINHOLE; default OPENCV
MATCHER=pose_guided             默认位姿引导；也可用 sequential、exhaustive、auto
COLMAP_SIFT_MAX_IMAGE_SIZE=2000 仅用于 SIFT，Splatfacto 仍读取原始 4K 图片
COLMAP_SIFT_PEAK_THRESHOLD=0.00075 降采样 SIFT 的细节检测阈值
POSE_TEMPORAL_NEIGHBORS=12      初始前后时间邻居半径
POSE_SPATIAL_NEIGHBORS=20       初始 2m 内空间邻居数
POSE_RETRY_TEMPORAL_NEIGHBORS=30 质量不足时扩大一次
POSE_RETRY_SPATIAL_NEIGHBORS=40 质量不足时扩大一次（4m 内）
COLMAP_USE_GPU=0                local COLMAP is CPU-only by default
REFINE_FOCAL_LENGTH=1           optimize focal length during BA
REFINE_PRINCIPAL_POINT=0        keep principal point fixed by default
REFINE_EXTRA_PARAMS=1           optimize OPENCV distortion by default
FORCE=1                         rebuild output
```

Output:

```text
$ARCORE_DATASET/outputs/colmap_refined/
  database.db
  images/
  sparse_init_text/
  sparse_init/
  sparse/0/
  transforms_refined.json
  transforms_refined_for_splatfacto.json
  sparse_points.ply
  reports/
  logs/
```

The strict GS gate is `reports/colmap_quality_gate.json`. The default requires
track length `>=3.0`, observations/image `>=800`, reprojection error `<=2.5px`,
and points `>=max(10000, 150 * image_count)`. Pose-guided matching expands its
neighbors once when this gate fails; it never falls back to exhaustive silently.

## 5. Splatfacto Training

```bash
SPLATFACTO_ITERATIONS=30000 FORCE=1 scripts/run_arcore_splatfacto.sh "$ARCORE_DATASET"
```

Parameters:

```text
COLMAP_DATASET=...              override refined COLMAP dataset
SPLATFACTO_OUTPUT=...           override training output directory
SPLATFACTO_METHOD=splatfacto    splatfacto or splatfacto-big
SPLATFACTO_ITERATIONS=30000     training iterations
SPLATFACTO_EXTRA_ARGS=...       extra args appended to ns-train
NERFSTUDIO_VENV=...             default third_party/nerfstudio/.venv
GPU=0                           CUDA_VISIBLE_DEVICES value
SKIP_TRAIN=1                    validate input only
EXPORT_ONLY=1                   export latest existing run only
FORCE=1                         rebuild output
```

Output:

```text
$ARCORE_DATASET/outputs/splatfacto_colmap_refined/exports/splatfacto_splat.ply
```

## Legacy

The old camera.bag / FastLIO fisheye / FastGS / DN-Splatter / blur-ablation
scripts are no longer the main path. They are kept under:

```text
scripts/legacy/metacam_camera_bag_3dgs/
```
