#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

usage() {
  cat >&2 <<USAGE
Usage: scripts/run_colmap31.sh <dataset_dir>

Use FastLIO camera.bag as pose initialization, split fisheye images into
virtual pinhole views, run COLMAP, and align the FastLIO point cloud for 3DGS.

Expected dataset layout:
  <dataset_dir>/intermediate/rosbag_input/data_0.bag
  <dataset_dir>/outputs/fastlio/camera.bag
  <dataset_dir>/outputs/fastlio/colored_pointcloud.ply
  <dataset_dir>/info/calibration.json

Outputs:
  <dataset_dir>/outputs/3dgs/colmap_fastlio_init_multiview_fov90_2hz_3views_1280

Environment:
  SAMPLE_FPS              default: 2
  VIEWS                   default: center,left,right
  VIEW_FOV                default: 90
  OUTPUT_SIZE             default: auto; new 2912x2912 firmware data resolves to 1280 at FOV 90
  TEMPORAL_NEIGHBORS      default: 3
  COLMAP_RECON_MODE       slam_ba or visual_mapper; default: slam_ba
  COLMAP_REFINE_INTRINSICS set to 1 to refine per-virtual-camera fx/fy/cx/cy; default: 0
  MAPPER_GLOBAL_BA_IMAGES_FREQ       visual_mapper only; default: 1200
  MAPPER_GLOBAL_BA_IMAGES_RATIO      visual_mapper only; default: 1000
  MAPPER_GLOBAL_BA_POINTS_RATIO      visual_mapper only; default: 1000
  MAPPER_GLOBAL_BA_MAX_ITERATIONS    visual_mapper only; default: 15
  MAPPER_GLOBAL_BA_MAX_REFINEMENTS   visual_mapper only; default: 1
  MAPPER_LOCAL_BA_MAX_ITERATIONS     visual_mapper only; default: 12
  COLMAP_USE_GPU          default: auto, uses 0 when COLMAP is built without CUDA
  COLMAP_RUN_PREFIX       optional, e.g. 'xvfb-run -a'
  COLMAP_OUTPUT           override output dataset directory
  FORCE                   set to 1 to rebuild output
USAGE
}

log() {
  printf '[metacam-colmap] %s\n' "$*"
}

die() {
  printf '[metacam-colmap] ERROR: %s\n' "$*" >&2
  exit 1
}

resolve_path() {
  python3 -c 'import pathlib, sys; print(pathlib.Path(sys.argv[1]).expanduser().resolve())' "$1"
}

require_file() {
  local path="$1"
  [[ -f "$path" ]] || die "Missing required file: $path"
}

if [[ $# -eq 1 && "$1" =~ ^(-h|--help)$ ]]; then
  usage
  exit 0
fi

if [[ $# -ne 1 ]]; then
  usage
  exit 1
fi

command -v python3 >/dev/null 2>&1 || die "python3 is required"

DATASET_DIR="$(resolve_path "$1")"
[[ -d "${DATASET_DIR}" ]] || die "Dataset directory does not exist: ${DATASET_DIR}"

RAW_BAG="${RAW_BAG:-${DATASET_DIR}/intermediate/rosbag_input/data_0.bag}"
CAMERA_BAG="${CAMERA_BAG:-${DATASET_DIR}/outputs/fastlio/camera.bag}"
CALIBRATION="${CALIBRATION:-${DATASET_DIR}/info/calibration.json}"
FASTLIO_OUT="${FASTLIO_OUT:-${DATASET_DIR}/outputs/fastlio}"
FASTLIO_PLY="${FASTLIO_PLY:-${FASTLIO_OUT}/colored_pointcloud.ply}"
FASTLIO_PCD="${FASTLIO_PCD:-${FASTLIO_OUT}/colored_pointcloud.pcd}"
THREEDGS_DIR="${THREEDGS_DIR:-${DATASET_DIR}/outputs/3dgs}"
COLMAP_OUTPUT="${COLMAP_OUTPUT:-${THREEDGS_DIR}/colmap_fastlio_init_multiview_fov90_2hz_3views_1280}"
LIDAR_LINK_DIR="${LIDAR_LINK_DIR:-${THREEDGS_DIR}/fastlio_lidar_for_colmap}"

SAMPLE_FPS="${SAMPLE_FPS:-2}"
VIEWS="${VIEWS:-center,left,right}"
VIEW_FOV="${VIEW_FOV:-90}"
OUTPUT_SIZE="${OUTPUT_SIZE:-auto}"
TEMPORAL_NEIGHBORS="${TEMPORAL_NEIGHBORS:-3}"
COLMAP_RECON_MODE="${COLMAP_RECON_MODE:-slam_ba}"
COLMAP_REFINE_INTRINSICS="${COLMAP_REFINE_INTRINSICS:-0}"
COLMAP_USE_GPU="${COLMAP_USE_GPU:-auto}"
COLMAP_RUN_PREFIX="${COLMAP_RUN_PREFIX:-}"
FORCE="${FORCE:-0}"

RUN_COLMAP_SCRIPT="${REPO_ROOT}/scripts/metacam/run_colmap_multiview_from_slam.sh"

require_file "${RAW_BAG}"
require_file "${CAMERA_BAG}"
require_file "${CALIBRATION}"
require_file "${FASTLIO_PLY}"
require_file "${RUN_COLMAP_SCRIPT}"

if [[ "${COLMAP_USE_GPU}" == "auto" ]]; then
  if command -v colmap >/dev/null 2>&1 && colmap -h 2>/dev/null | grep -q 'without CUDA'; then
    COLMAP_USE_GPU="0"
  else
    COLMAP_USE_GPU="1"
  fi
fi

log "dataset: ${DATASET_DIR}"
log "raw bag: ${RAW_BAG}"
log "camera bag: ${CAMERA_BAG}"
log "FastLIO PLY: ${FASTLIO_PLY}"
log "output: ${COLMAP_OUTPUT}"
log "sampling: ${SAMPLE_FPS} Hz, views=${VIEWS}, fov=${VIEW_FOV}, size=${OUTPUT_SIZE}, recon=${COLMAP_RECON_MODE}, refine_intrinsics=${COLMAP_REFINE_INTRINSICS}"
if [[ "${OUTPUT_SIZE}" == "auto" && "${VIEW_FOV}" == "90" ]]; then
  log "new 2912x2912 firmware data auto-resolves to 1280x1280 virtual pinhole views"
fi

mkdir -p "${LIDAR_LINK_DIR}"
ln -sf "${FASTLIO_PLY}" "${LIDAR_LINK_DIR}/lidar.ply"
if [[ -f "${FASTLIO_PCD}" ]]; then
  ln -sf "${FASTLIO_PCD}" "${LIDAR_LINK_DIR}/lidar.pcd"
fi

ARGS=(
  --raw-bag "${RAW_BAG}"
  --camera-bag "${CAMERA_BAG}"
  --calibration "${CALIBRATION}"
  --slam-out-dir "${LIDAR_LINK_DIR}"
  --output "${COLMAP_OUTPUT}"
  --sample-fps "${SAMPLE_FPS}"
  --view-fov "${VIEW_FOV}"
  --output-size "${OUTPUT_SIZE}"
  --views "${VIEWS}"
  --temporal-neighbors "${TEMPORAL_NEIGHBORS}"
  --recon-mode "${COLMAP_RECON_MODE}"
  --colmap-use-gpu "${COLMAP_USE_GPU}"
)

if [[ -n "${COLMAP_RUN_PREFIX}" ]]; then
  ARGS+=(--colmap-run-prefix "${COLMAP_RUN_PREFIX}")
fi
if [[ "${FORCE}" == "1" ]]; then
  ARGS+=(--force)
fi

"${RUN_COLMAP_SCRIPT}" "${ARGS[@]}"

require_file "${COLMAP_OUTPUT}/manifest.json"
require_file "${COLMAP_OUTPUT}/sparse/0/images.bin"
require_file "${COLMAP_OUTPUT}/lidar_init_for_3dgs.ply"

log "done"
log "COLMAP dataset: ${COLMAP_OUTPUT}"
log "FastGS LiDAR init: ${COLMAP_OUTPUT}/lidar_init_for_3dgs.ply"
