#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

usage() {
  cat >&2 <<USAGE
Usage: scripts/run_full31.sh <dataset_dir>

Run the current MetaCam high-resolution main pipeline:
  1. FASTLIO
  2. COLMAP with FastLIO pose init, FOV 90, 2 Hz, center/left/right views
  3. FastGS

Default outputs:
  <dataset_dir>/outputs/fastlio
  <dataset_dir>/outputs/3dgs/colmap_fastlio_init_multiview_fov90_2hz_3views_1280
  <dataset_dir>/outputs/3dgs/fastgs_fastlio_init_multiview_fov90_2hz_3views_1280

Environment:
  FORCE                   set to 1 to rebuild COLMAP/FastGS outputs
  SKIP_FASTLIO            set to 1 to reuse existing outputs/fastlio
  SKIP_COLMAP             set to 1 to reuse existing COLMAP dataset
  SKIP_FASTGS             set to 1 to stop after COLMAP
  SAMPLE_FPS              default passed through: 2
  VIEWS                   default passed through: center,left,right
  VIEW_FOV                default passed through: 90
  OUTPUT_SIZE             default passed through: auto
  TEMPORAL_NEIGHBORS      default passed through: 3
  COLMAP_RECON_MODE       default passed through: slam_ba
  FASTGS_ITERATIONS       default passed through: 30000
  FASTGS_TARGET_POINTS    default passed through: 200000
  GPU                     default passed through: 0
  ONLY                    default passed through: all
USAGE
}

log() {
  printf '[metacam-full] %s\n' "$*"
}

die() {
  printf '[metacam-full] ERROR: %s\n' "$*" >&2
  exit 1
}

resolve_path() {
  python3 -c 'import pathlib, sys; print(pathlib.Path(sys.argv[1]).expanduser().resolve())' "$1"
}

require_file() {
  local path="$1"
  [[ -f "$path" ]] || die "Missing required file: $path"
}

require_path() {
  local path="$1"
  [[ -e "$path" ]] || die "Missing required path: $path"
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

SKIP_FASTLIO="${SKIP_FASTLIO:-0}"
SKIP_COLMAP="${SKIP_COLMAP:-0}"
SKIP_FASTGS="${SKIP_FASTGS:-0}"
DEFAULT_COLMAP_DATASET="${DATASET_DIR}/outputs/3dgs/colmap_fastlio_init_multiview_fov90_2hz_3views_1280"
DEFAULT_FASTGS_OUTPUT="${DATASET_DIR}/outputs/3dgs/fastgs_fastlio_init_multiview_fov90_2hz_3views_1280"
COLMAP_DATASET_FOR_FASTGS="${COLMAP_DATASET:-${COLMAP_OUTPUT:-${DEFAULT_COLMAP_DATASET}}}"

FASTLIO_SCRIPT="${SCRIPT_DIR}/run_fastlio31.sh"
COLMAP_SCRIPT="${SCRIPT_DIR}/run_colmap31.sh"
FASTGS_SCRIPT="${SCRIPT_DIR}/run_fastgs31.sh"

require_file "${FASTLIO_SCRIPT}"
require_file "${COLMAP_SCRIPT}"
require_file "${FASTGS_SCRIPT}"

log "dataset: ${DATASET_DIR}"
log "pipeline: FASTLIO -> COLMAP fov90 2hz 3views -> FastGS"

if [[ "${SKIP_FASTLIO}" == "1" ]]; then
  log "SKIP_FASTLIO=1, reusing existing FastLIO outputs"
  require_file "${DATASET_DIR}/outputs/fastlio/camera.bag"
  require_file "${DATASET_DIR}/outputs/fastlio/colored_pointcloud.ply"
else
  log "step 1/3: FASTLIO"
  "${FASTLIO_SCRIPT}" "${DATASET_DIR}"
fi

if [[ "${SKIP_COLMAP}" == "1" ]]; then
  log "SKIP_COLMAP=1, reusing existing COLMAP dataset"
  require_path "${COLMAP_DATASET_FOR_FASTGS}/sparse/0"
  require_file "${COLMAP_DATASET_FOR_FASTGS}/lidar_init_for_3dgs.ply"
else
  log "step 2/3: COLMAP"
  SAMPLE_FPS="${SAMPLE_FPS:-2}" \
  VIEWS="${VIEWS:-center,left,right}" \
  VIEW_FOV="${VIEW_FOV:-90}" \
  OUTPUT_SIZE="${OUTPUT_SIZE:-auto}" \
  TEMPORAL_NEIGHBORS="${TEMPORAL_NEIGHBORS:-3}" \
  COLMAP_RECON_MODE="${COLMAP_RECON_MODE:-slam_ba}" \
  FORCE="${FORCE:-0}" \
    "${COLMAP_SCRIPT}" "${DATASET_DIR}"
fi

if [[ "${SKIP_FASTGS}" == "1" ]]; then
  log "SKIP_FASTGS=1, stopping after COLMAP"
  exit 0
fi

log "step 3/3: FastGS"
FASTGS_ITERATIONS="${FASTGS_ITERATIONS:-30000}" \
FASTGS_TARGET_POINTS="${FASTGS_TARGET_POINTS:-200000}" \
GPU="${GPU:-0}" \
ONLY="${ONLY:-all}" \
COLMAP_DATASET="${COLMAP_DATASET_FOR_FASTGS}" \
FORCE="${FORCE:-0}" \
  "${FASTGS_SCRIPT}" "${DATASET_DIR}"

log "done"
log "FastLIO: ${DATASET_DIR}/outputs/fastlio"
log "COLMAP: ${COLMAP_DATASET_FOR_FASTGS}"
log "FastGS: ${FASTGS_OUTPUT:-${DEFAULT_FASTGS_OUTPUT}}"
