#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Run the MetaCam SLAM-initialized multi-view pinhole COLMAP pipeline.

Usage:
  scripts/metacam/run_colmap_multiview_from_slam.sh \
    --raw-bag /abs/path/data_0.bag \
    --camera-bag /abs/path/fast_livo2_edu2/camera.bag \
    --calibration /abs/path/info/calibration.json \
    --output /abs/path/colmap_multiview_pinhole_fov90_2hz_5views \
    --force

Required arguments:
  --raw-bag             raw ROS1 bag containing /camera/left/jpeg and /camera/right/jpeg
  --camera-bag          FAST-LIVO camera.bag containing image0_odom/image1_odom
  --calibration         MetaCam calibration.json
  --output              output COLMAP dataset directory

Optional arguments:
  --slam-out-dir PATH   FAST-LIVO output dir, used to copy and align lidar.ply; default dirname(camera-bag)
  --sample-fps VALUE    per-camera physical frame sample rate, default 2
  --view-fov VALUE      virtual pinhole view FOV, default 90
  --output-size VALUE   virtual pinhole image size, default 1024
  --views LIST          comma-separated virtual views, default center,left,right,up,down
  --temporal-neighbors N default 2 for explicit pair-list matching
  --recon-mode MODE     slam_ba or visual_mapper; default slam_ba
  --colmap-use-gpu 0|1  default 1
  --colmap-run-prefix CMD command prefix for COLMAP, e.g. 'xvfb-run -a'
  --force               rebuild output directory

Environment for visual_mapper:
  MAPPER_GLOBAL_BA_IMAGES_FREQ       default 1200
  MAPPER_GLOBAL_BA_IMAGES_RATIO      default 1000
  MAPPER_GLOBAL_BA_POINTS_RATIO      default 1000
  MAPPER_GLOBAL_BA_MAX_ITERATIONS    default 15
  MAPPER_GLOBAL_BA_MAX_REFINEMENTS   default 1
  MAPPER_LOCAL_BA_MAX_ITERATIONS     default 12
  FINAL_BA_MAX_ITERATIONS            default 8
  COLMAP_REFINE_INTRINSICS           set to 1 to refine per-virtual-camera fx/fy/cx/cy
EOF
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
METACAM_ROOT="${METACAM_ROOT:-$(cd "$SCRIPT_DIR/../.." && pwd)}"
PREPARE_SCRIPT="$METACAM_ROOT/scripts/metacam/prepare_multiview_pinhole_colmap_from_slam.py"
ALIGN_SCRIPT="$METACAM_ROOT/scripts/metacam/align_lidar_to_refined_colmap.py"

RAW_BAG=""
CAMERA_BAG=""
CALIBRATION=""
OUTPUT_DIR=""
SLAM_OUT_DIR=""
SAMPLE_FPS="2"
VIEW_FOV="90"
OUTPUT_SIZE="1024"
VIEWS="center,left,right,up,down"
TEMPORAL_NEIGHBORS="2"
RECON_MODE="slam_ba"
COLMAP_USE_GPU="${COLMAP_USE_GPU:-1}"
COLMAP_RUN_PREFIX="${COLMAP_RUN_PREFIX:-}"
MAPPER_GLOBAL_BA_IMAGES_FREQ="${MAPPER_GLOBAL_BA_IMAGES_FREQ:-1200}"
MAPPER_GLOBAL_BA_IMAGES_RATIO="${MAPPER_GLOBAL_BA_IMAGES_RATIO:-1000}"
MAPPER_GLOBAL_BA_POINTS_RATIO="${MAPPER_GLOBAL_BA_POINTS_RATIO:-1000}"
MAPPER_GLOBAL_BA_MAX_ITERATIONS="${MAPPER_GLOBAL_BA_MAX_ITERATIONS:-15}"
MAPPER_GLOBAL_BA_MAX_REFINEMENTS="${MAPPER_GLOBAL_BA_MAX_REFINEMENTS:-1}"
MAPPER_LOCAL_BA_MAX_ITERATIONS="${MAPPER_LOCAL_BA_MAX_ITERATIONS:-12}"
FINAL_BA_MAX_ITERATIONS="${FINAL_BA_MAX_ITERATIONS:-8}"
COLMAP_REFINE_INTRINSICS="${COLMAP_REFINE_INTRINSICS:-0}"
FORCE=0
QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-offscreen}"
export QT_QPA_PLATFORM

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    --raw-bag) RAW_BAG="$2"; shift 2 ;;
    --camera-bag) CAMERA_BAG="$2"; shift 2 ;;
    --calibration) CALIBRATION="$2"; shift 2 ;;
    --output) OUTPUT_DIR="$2"; shift 2 ;;
    --slam-out-dir) SLAM_OUT_DIR="$2"; shift 2 ;;
    --sample-fps) SAMPLE_FPS="$2"; shift 2 ;;
    --view-fov) VIEW_FOV="$2"; shift 2 ;;
    --output-size) OUTPUT_SIZE="$2"; shift 2 ;;
    --views) VIEWS="$2"; shift 2 ;;
    --sequential-overlap) TEMPORAL_NEIGHBORS="$2"; shift 2 ;;
    --temporal-neighbors) TEMPORAL_NEIGHBORS="$2"; shift 2 ;;
    --recon-mode) RECON_MODE="$2"; shift 2 ;;
    --colmap-use-gpu) COLMAP_USE_GPU="$2"; shift 2 ;;
    --colmap-run-prefix) COLMAP_RUN_PREFIX="$2"; shift 2 ;;
    --force) FORCE=1; shift ;;
    *) echo "Unknown argument: $1" >&2; usage >&2; exit 1 ;;
  esac
done

if [[ -z "$RAW_BAG" || -z "$CAMERA_BAG" || -z "$CALIBRATION" || -z "$OUTPUT_DIR" ]]; then
  echo "Missing required arguments." >&2
  usage >&2
  exit 1
fi

if [[ -z "$SLAM_OUT_DIR" ]]; then
  SLAM_OUT_DIR="$(cd "$(dirname "$CAMERA_BAG")" && pwd)"
fi

case "$RECON_MODE" in
  slam_ba|visual_mapper)
    ;;
  *)
    echo "Invalid --recon-mode value: $RECON_MODE" >&2
    echo "Expected one of: slam_ba, visual_mapper" >&2
    exit 1
    ;;
esac

case "$COLMAP_REFINE_INTRINSICS" in
  0|1)
    ;;
  *)
    echo "Invalid COLMAP_REFINE_INTRINSICS value: $COLMAP_REFINE_INTRINSICS" >&2
    echo "Expected 0 or 1" >&2
    exit 1
    ;;
esac

REFINE_FOCAL_LENGTH="$COLMAP_REFINE_INTRINSICS"
REFINE_PRINCIPAL_POINT="$COLMAP_REFINE_INTRINSICS"
REFINE_EXTRA_PARAMS="0"

if [[ -z "$COLMAP_RUN_PREFIX" && "$COLMAP_USE_GPU" == "1" && -z "${DISPLAY:-}" ]] && command -v xvfb-run >/dev/null 2>&1; then
  COLMAP_RUN_PREFIX="xvfb-run -a"
fi

COLMAP_PREFIX=()
if [[ -n "$COLMAP_RUN_PREFIX" ]]; then
  # shellcheck disable=SC2206
  COLMAP_PREFIX=($COLMAP_RUN_PREFIX)
fi

run_colmap() {
  "${COLMAP_PREFIX[@]}" colmap "$@"
}

DATABASE_PATH="$OUTPUT_DIR/database.db"
IMAGE_DIR="$OUTPUT_DIR/images"
SPARSE_INIT="$OUTPUT_DIR/sparse_init"
SPARSE_TRIANGULATED="$OUTPUT_DIR/sparse_triangulated"
SPARSE_MAPPER="$OUTPUT_DIR/sparse_mapper"
SPARSE_REFINED="$OUTPUT_DIR/sparse_refined"
SPARSE_REFINED_TXT="$OUTPUT_DIR/reports/sparse_refined_txt"
FINAL_SPARSE="$OUTPUT_DIR/sparse/0"
REPORTS_DIR="$OUTPUT_DIR/reports"

for required_file in "$RAW_BAG" "$CAMERA_BAG" "$CALIBRATION" "$PREPARE_SCRIPT" "$ALIGN_SCRIPT"; do
  if [[ ! -f "$required_file" ]]; then
    echo "Missing required file: $required_file" >&2
    exit 1
  fi
done

cat <<EOF
MetaCam multiview COLMAP configuration:
  METACAM_ROOT:       $METACAM_ROOT
  SLAM_OUT_DIR:       $SLAM_OUT_DIR
  RAW_BAG:            $RAW_BAG
  CAMERA_BAG:         $CAMERA_BAG
  CALIBRATION:        $CALIBRATION
  OUTPUT_DIR:         $OUTPUT_DIR
  SAMPLE_FPS:         $SAMPLE_FPS
  VIEW_FOV:           $VIEW_FOV
  OUTPUT_SIZE:        $OUTPUT_SIZE
  VIEWS:              $VIEWS
  TEMPORAL_NEIGHBORS:  $TEMPORAL_NEIGHBORS
  RECON_MODE:         $RECON_MODE
  REFINE_INTRINSICS:  $COLMAP_REFINE_INTRINSICS
  COLMAP_USE_GPU:     $COLMAP_USE_GPU
  COLMAP_PREFIX:      ${COLMAP_RUN_PREFIX:-<none>}
EOF

if [[ "$FORCE" == "1" ]]; then
  rm -rf "$OUTPUT_DIR"
fi

if [[ -f "$DATABASE_PATH" && "$FORCE" != "1" ]]; then
  echo "Refusing to overwrite existing COLMAP database: $DATABASE_PATH" >&2
  exit 1
fi

mkdir -p "$OUTPUT_DIR" "$REPORTS_DIR"
PREPARE_FORCE_ARGS=()
if [[ "$FORCE" == "1" ]]; then
  PREPARE_FORCE_ARGS+=(--force)
fi

python3 "$PREPARE_SCRIPT" prepare \
  --raw-bag "$RAW_BAG" \
  --camera-bag "$CAMERA_BAG" \
  --calibration "$CALIBRATION" \
  --output "$OUTPUT_DIR" \
  --sample-fps "$SAMPLE_FPS" \
  --view-fov "$VIEW_FOV" \
  --output-size "$OUTPUT_SIZE" \
  --views "$VIEWS" \
  "${PREPARE_FORCE_ARGS[@]}"

CAMERA_PARAMS="$(python3 - <<PY
import json
from pathlib import Path
data=json.loads(Path("$OUTPUT_DIR/manifest.json").read_text())
p=data["virtual_camera"]["params"]
print(f'{p["fx"]},{p["fy"]},{p["cx"]},{p["cy"]}')
PY
)"

run_colmap feature_extractor \
  --database_path "$DATABASE_PATH" \
  --image_path "$IMAGE_DIR" \
  --ImageReader.camera_model PINHOLE \
  --ImageReader.camera_params "$CAMERA_PARAMS" \
  --ImageReader.single_camera 1 \
  --SiftExtraction.max_num_features 8192 \
  --SiftExtraction.use_gpu "$COLMAP_USE_GPU"

python3 "$PREPARE_SCRIPT" write-init \
  --manifest "$OUTPUT_DIR/manifest.json" \
  --database "$DATABASE_PATH" \
  --output "$SPARSE_INIT"

run_colmap model_analyzer --path "$SPARSE_INIT"

PAIR_LIST="$REPORTS_DIR/match_pairs.txt"
python3 "$PREPARE_SCRIPT" write-pairs \
  --manifest "$OUTPUT_DIR/manifest.json" \
  --output "$PAIR_LIST" \
  --report "$REPORTS_DIR/match_pairs_summary.json" \
  --temporal-neighbors "$TEMPORAL_NEIGHBORS" \
  --temporal-center-cross

run_colmap matches_importer \
  --database_path "$DATABASE_PATH" \
  --match_list_path "$PAIR_LIST" \
  --match_type pairs \
  --SiftMatching.use_gpu "$COLMAP_USE_GPU"

rm -rf "$SPARSE_TRIANGULATED" "$SPARSE_MAPPER" "$SPARSE_REFINED" "$SPARSE_REFINED_TXT" "$FINAL_SPARSE"
mkdir -p "$SPARSE_TRIANGULATED" "$SPARSE_MAPPER" "$SPARSE_REFINED" "$SPARSE_REFINED_TXT" "$FINAL_SPARSE"

if [[ "$RECON_MODE" == "slam_ba" ]]; then
  run_colmap point_triangulator \
    --database_path "$DATABASE_PATH" \
    --image_path "$IMAGE_DIR" \
    --input_path "$SPARSE_INIT" \
    --output_path "$SPARSE_TRIANGULATED" \
    --Mapper.ba_refine_focal_length "$REFINE_FOCAL_LENGTH" \
    --Mapper.ba_refine_principal_point "$REFINE_PRINCIPAL_POINT" \
    --Mapper.ba_refine_extra_params "$REFINE_EXTRA_PARAMS"

  run_colmap bundle_adjuster \
    --input_path "$SPARSE_TRIANGULATED" \
    --output_path "$SPARSE_REFINED" \
    --BundleAdjustment.refine_focal_length "$REFINE_FOCAL_LENGTH" \
    --BundleAdjustment.refine_principal_point "$REFINE_PRINCIPAL_POINT" \
    --BundleAdjustment.refine_extra_params "$REFINE_EXTRA_PARAMS" \
    --BundleAdjustment.max_num_iterations "$FINAL_BA_MAX_ITERATIONS"
else
  run_colmap mapper \
    --database_path "$DATABASE_PATH" \
    --image_path "$IMAGE_DIR" \
    --output_path "$SPARSE_MAPPER" \
    --Mapper.ba_refine_focal_length "$REFINE_FOCAL_LENGTH" \
    --Mapper.ba_refine_principal_point "$REFINE_PRINCIPAL_POINT" \
    --Mapper.ba_refine_extra_params "$REFINE_EXTRA_PARAMS" \
    --Mapper.ba_global_images_freq "$MAPPER_GLOBAL_BA_IMAGES_FREQ" \
    --Mapper.ba_global_images_ratio "$MAPPER_GLOBAL_BA_IMAGES_RATIO" \
    --Mapper.ba_global_points_ratio "$MAPPER_GLOBAL_BA_POINTS_RATIO" \
    --Mapper.ba_global_max_num_iterations "$MAPPER_GLOBAL_BA_MAX_ITERATIONS" \
    --Mapper.ba_global_max_refinements "$MAPPER_GLOBAL_BA_MAX_REFINEMENTS" \
    --Mapper.ba_local_max_num_iterations "$MAPPER_LOCAL_BA_MAX_ITERATIONS"

  BEST_MAPPER_MODEL="$(python3 - <<PY
import subprocess
from pathlib import Path

root = Path("$SPARSE_MAPPER")
candidates = [path for path in root.iterdir() if path.is_dir() and (path / "images.bin").exists()]
if not candidates:
    raise SystemExit(f"no mapper model found under {root}")
best = None
best_images = -1
for path in candidates:
    proc = subprocess.run(["colmap", "model_analyzer", "--path", str(path)], text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True)
    count = -1
    for line in proc.stdout.splitlines():
        if line.startswith("Registered images:"):
            count = int(line.split(":", 1)[1].strip())
            break
    if count > best_images:
        best = path
        best_images = count
if best is None:
    raise SystemExit("failed to select mapper model")
print(best)
PY
)"
  echo "Selected mapper model: $BEST_MAPPER_MODEL"

  run_colmap bundle_adjuster \
    --input_path "$BEST_MAPPER_MODEL" \
    --output_path "$SPARSE_REFINED" \
    --BundleAdjustment.refine_focal_length "$REFINE_FOCAL_LENGTH" \
    --BundleAdjustment.refine_principal_point "$REFINE_PRINCIPAL_POINT" \
    --BundleAdjustment.refine_extra_params "$REFINE_EXTRA_PARAMS" \
    --BundleAdjustment.max_num_iterations "$FINAL_BA_MAX_ITERATIONS"
fi

run_colmap model_converter \
  --input_path "$SPARSE_REFINED" \
  --output_path "$SPARSE_REFINED_TXT" \
  --output_type TXT

python3 "$PREPARE_SCRIPT" compare \
  --init-model "$SPARSE_INIT" \
  --refined-model "$SPARSE_REFINED_TXT" \
  --output "$REPORTS_DIR/pose_delta_after_ba.json"

cp "$SPARSE_REFINED"/cameras.* "$FINAL_SPARSE"/
cp "$SPARSE_REFINED"/images.* "$FINAL_SPARSE"/
cp "$SPARSE_REFINED"/points3D.* "$FINAL_SPARSE"/

for file in lidar.pcd lidar.ply; do
  if [[ -f "$SLAM_OUT_DIR/$file" ]]; then
    cp "$SLAM_OUT_DIR/$file" "$OUTPUT_DIR/$file"
  fi
done

if [[ -f "$OUTPUT_DIR/lidar.ply" ]]; then
  python3 "$ALIGN_SCRIPT" \
    --init-model "$SPARSE_INIT" \
    --refined-model "$SPARSE_REFINED_TXT" \
    --input-ply "$OUTPUT_DIR/lidar.ply" \
    --output-ply "$OUTPUT_DIR/lidar_init_for_3dgs.ply" \
    --report "$REPORTS_DIR/lidar_to_refined_colmap_sim3.json" \
    --group-physical-frames
else
  echo "Warning: no lidar.ply found in $SLAM_OUT_DIR; skipping LiDAR alignment." >&2
fi

run_colmap model_analyzer --path "$FINAL_SPARSE"

echo "Done. 3DGS-ready multiview COLMAP dataset:"
echo "  $OUTPUT_DIR"
echo "Initial model:"
echo "  $SPARSE_INIT"
echo "Refined model:"
echo "  $FINAL_SPARSE"
