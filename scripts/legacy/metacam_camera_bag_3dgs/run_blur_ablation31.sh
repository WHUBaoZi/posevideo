#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

usage() {
  cat >&2 <<USAGE
Usage: scripts/run_blur_ablation31.sh <dataset_dir>

Run the six MetaCam blur diagnosis experiments without rerunning FastLIO.

Default experiment root:
  <dataset_dir>/outputs/3dgs/blur_ablation_fov_view_mapper

Experiments:
  E0_baseline_3v90_slam   existing baseline, 3 views, FOV 90, slam_ba
  E1_3v90_mapper          3 views, FOV 90, visual_mapper
  E2_center90_slam        center only, FOV 90, slam_ba
  E3_center75_slam        center only, FOV 75, 1280, slam_ba
  E4_3v75_slam            3 views, FOV 75, 1280, slam_ba
  E5_center75_mapper      center only, FOV 75, 1280, visual_mapper

Environment:
  EXPERIMENT_ROOT          override experiment output root
  FORCE                    set to 1 to rebuild non-baseline experiment outputs
  REBUILD_BASELINE         set to 1 to rebuild E0 under EXPERIMENT_ROOT; default reuses existing main outputs
  RUN_FASTGS               set to 0 to run COLMAP only; default 1
  FASTGS_ITERATIONS        default: 30000
  FASTGS_TARGET_POINTS     default: 200000
  GPU                      default: 0
  COLMAP_USE_GPU           default: auto
USAGE
}

log() {
  printf '[metacam-blur-ablation] %s\n' "$*"
}

die() {
  printf '[metacam-blur-ablation] ERROR: %s\n' "$*" >&2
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

DATASET_DIR="$(resolve_path "$1")"
[[ -d "$DATASET_DIR" ]] || die "Dataset directory does not exist: $DATASET_DIR"

RUN_COLMAP_SCRIPT="${SCRIPT_DIR}/run_colmap31.sh"
RUN_FASTGS_SCRIPT="${SCRIPT_DIR}/run_fastgs31.sh"
SUMMARY_SCRIPT="${REPO_ROOT}/scripts/metacam/summarize_blur_ablation.py"

require_file "$RUN_COLMAP_SCRIPT"
require_file "$RUN_FASTGS_SCRIPT"
require_file "$SUMMARY_SCRIPT"
require_file "$DATASET_DIR/outputs/fastlio/camera.bag"
require_file "$DATASET_DIR/outputs/fastlio/colored_pointcloud.ply"

EXPERIMENT_ROOT="${EXPERIMENT_ROOT:-$DATASET_DIR/outputs/3dgs/blur_ablation_fov_view_mapper}"
COLMAP_ROOT="$EXPERIMENT_ROOT/colmap"
FASTGS_ROOT="$EXPERIMENT_ROOT/fastgs"
FORCE="${FORCE:-0}"
REBUILD_BASELINE="${REBUILD_BASELINE:-0}"
RUN_FASTGS="${RUN_FASTGS:-1}"
FASTGS_ITERATIONS="${FASTGS_ITERATIONS:-30000}"
FASTGS_TARGET_POINTS="${FASTGS_TARGET_POINTS:-200000}"
GPU="${GPU:-0}"
COLMAP_USE_GPU="${COLMAP_USE_GPU:-auto}"

DEFAULT_COLMAP="$DATASET_DIR/outputs/3dgs/colmap_fastlio_init_multiview_fov90_2hz_3views_1280"
DEFAULT_FASTGS="$DATASET_DIR/outputs/3dgs/fastgs_fastlio_init_multiview_fov90_2hz_3views_1280"

mkdir -p "$COLMAP_ROOT" "$FASTGS_ROOT"

link_dir() {
  local source="$1"
  local target="$2"
  require_path "$source"
  rm -rf "$target"
  ln -s "$source" "$target"
}

run_one() {
  local name="$1"
  local views="$2"
  local fov="$3"
  local output_size="$4"
  local recon_mode="$5"
  local colmap_out="$COLMAP_ROOT/$name"
  local fastgs_out="$FASTGS_ROOT/$name"

  log "experiment: $name"
  log "config: views=$views fov=$fov output_size=$output_size recon=$recon_mode"

  if [[ "$name" == "E0_baseline_3v90_slam" && "$REBUILD_BASELINE" != "1" ]]; then
    log "reusing existing baseline outputs"
    require_path "$DEFAULT_COLMAP/sparse/0"
    require_file "$DEFAULT_COLMAP/lidar_init_for_3dgs.ply"
    link_dir "$DEFAULT_COLMAP" "$colmap_out"
    if [[ -d "$DEFAULT_FASTGS" ]]; then
      link_dir "$DEFAULT_FASTGS" "$fastgs_out"
    fi
    return
  fi

  if [[ -d "$colmap_out/sparse/0" && -f "$colmap_out/lidar_init_for_3dgs.ply" && "$FORCE" != "1" ]]; then
    log "reusing COLMAP output: $colmap_out"
  else
    COLMAP_OUTPUT="$colmap_out" \
    SAMPLE_FPS=2 \
    VIEWS="$views" \
    VIEW_FOV="$fov" \
    OUTPUT_SIZE="$output_size" \
    TEMPORAL_NEIGHBORS=3 \
    COLMAP_RECON_MODE="$recon_mode" \
    COLMAP_USE_GPU="$COLMAP_USE_GPU" \
    FORCE="$FORCE" \
      "$RUN_COLMAP_SCRIPT" "$DATASET_DIR"
  fi

  if [[ "$RUN_FASTGS" != "1" ]]; then
    log "RUN_FASTGS=0, skipping FastGS for $name"
    return
  fi

  if [[ -f "$fastgs_out/exports/colmap_sparse_splat.ply" && "$FORCE" != "1" ]]; then
    log "reusing FastGS output: $fastgs_out"
  else
    COLMAP_DATASET="$colmap_out" \
    FASTGS_OUTPUT="$fastgs_out" \
    ONLY=colmap_sparse \
    FASTGS_ITERATIONS="$FASTGS_ITERATIONS" \
    FASTGS_TARGET_POINTS="$FASTGS_TARGET_POINTS" \
    GPU="$GPU" \
    FORCE="$FORCE" \
      "$RUN_FASTGS_SCRIPT" "$DATASET_DIR"
  fi
}

log "dataset: $DATASET_DIR"
log "experiment root: $EXPERIMENT_ROOT"
log "RUN_FASTGS=$RUN_FASTGS FORCE=$FORCE REBUILD_BASELINE=$REBUILD_BASELINE"

run_one "E0_baseline_3v90_slam" "center,left,right" "90" "auto" "slam_ba"
run_one "E1_3v90_mapper" "center,left,right" "90" "auto" "visual_mapper"
run_one "E2_center90_slam" "center" "90" "auto" "slam_ba"
run_one "E3_center75_slam" "center" "75" "1280" "slam_ba"
run_one "E4_3v75_slam" "center,left,right" "75" "1280" "slam_ba"
run_one "E5_center75_mapper" "center" "75" "1280" "visual_mapper"

python3 "$SUMMARY_SCRIPT" \
  --dataset-dir "$DATASET_DIR" \
  --experiment-root "$EXPERIMENT_ROOT"

log "done"
log "summary: $EXPERIMENT_ROOT/ablation_summary.md"
