#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

usage() {
  cat >&2 <<USAGE
Usage: scripts/run_fastgs31.sh <dataset_dir>

Run FastGS from an existing MetaCam COLMAP dataset.

Expected default input:
  <dataset_dir>/outputs/3dgs/colmap_fastlio_init_multiview_fov90_2hz_3views_1280
  <dataset_dir>/outputs/3dgs/colmap_fastlio_init_multiview_fov90_2hz_3views_1280/lidar_init_for_3dgs.ply
  third_party/FastGS

Outputs:
  <dataset_dir>/outputs/3dgs/fastgs_fastlio_init_multiview_fov90_2hz_3views_1280

Environment:
  COLMAP_DATASET          override COLMAP dataset directory
  ALIGNED_LIDAR_PLY       override aligned LiDAR PLY
  FASTGS_ROOT             default: <repo>/third_party/FastGS
  FASTGS_OUTPUT           override output directory
  FASTGS_ITERATIONS       default: 30000
  FASTGS_RESOLUTION       default: 1
  FASTGS_TARGET_POINTS    default: 200000
  GPU                     default: 0
  ONLY                    all, colmap_sparse, or lidar_init; default: all
  SKIP_TRAIN              set to 1 to build/validate datasets only
  FORCE                   set to 1 to rebuild outputs
USAGE
}

log() {
  printf '[metacam-fastgs] %s\n' "$*"
}

die() {
  printf '[metacam-fastgs] ERROR: %s\n' "$*" >&2
  exit 1
}

resolve_path() {
  python3 -c 'import pathlib, sys; print(pathlib.Path(sys.argv[1]).expanduser().resolve())' "$1"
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

THREEDGS_DIR="${THREEDGS_DIR:-${DATASET_DIR}/outputs/3dgs}"
COLMAP_DATASET="${COLMAP_DATASET:-${THREEDGS_DIR}/colmap_fastlio_init_multiview_fov90_2hz_3views_1280}"
ALIGNED_LIDAR_PLY="${ALIGNED_LIDAR_PLY:-${COLMAP_DATASET}/lidar_init_for_3dgs.ply}"
FASTGS_ROOT="${FASTGS_ROOT:-${REPO_ROOT}/third_party/FastGS}"
FASTGS_OUTPUT="${FASTGS_OUTPUT:-${THREEDGS_DIR}/fastgs_fastlio_init_multiview_fov90_2hz_3views_1280}"

FASTGS_ITERATIONS="${FASTGS_ITERATIONS:-30000}"
FASTGS_RESOLUTION="${FASTGS_RESOLUTION:-1}"
FASTGS_TARGET_POINTS="${FASTGS_TARGET_POINTS:-200000}"
GPU="${GPU:-0}"
ONLY="${ONLY:-all}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"
FORCE="${FORCE:-0}"

RUN_FASTGS_SCRIPT="${REPO_ROOT}/scripts/metacam/run_fastgs_baseline.sh"

require_path "${COLMAP_DATASET}/images"
require_path "${COLMAP_DATASET}/sparse/0"
require_path "${ALIGNED_LIDAR_PLY}"
require_path "${FASTGS_ROOT}/train.py"
require_path "${RUN_FASTGS_SCRIPT}"

log "dataset: ${DATASET_DIR}"
log "COLMAP dataset: ${COLMAP_DATASET}"
log "aligned LiDAR: ${ALIGNED_LIDAR_PLY}"
log "output: ${FASTGS_OUTPUT}"
log "iterations=${FASTGS_ITERATIONS}, target_points=${FASTGS_TARGET_POINTS}, gpu=${GPU}, only=${ONLY}"

ARGS=(
  --colmap-dataset "${COLMAP_DATASET}"
  --aligned-lidar-ply "${ALIGNED_LIDAR_PLY}"
  --output "${FASTGS_OUTPUT}"
  --fastgs-root "${FASTGS_ROOT}"
  --iterations "${FASTGS_ITERATIONS}"
  --resolution "${FASTGS_RESOLUTION}"
  --target-points "${FASTGS_TARGET_POINTS}"
  --gpu "${GPU}"
  --only "${ONLY}"
)

if [[ "${FORCE}" == "1" ]]; then
  ARGS+=(--force)
fi
if [[ "${SKIP_TRAIN}" == "1" ]]; then
  ARGS+=(--skip-train)
fi

"${RUN_FASTGS_SCRIPT}" "${ARGS[@]}"

if [[ "${SKIP_TRAIN}" != "1" ]]; then
  require_path "${FASTGS_OUTPUT}/exports"
fi

log "done"
log "FastGS output: ${FASTGS_OUTPUT}"
