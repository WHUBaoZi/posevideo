#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

usage() {
  cat >&2 <<USAGE
Usage: scripts/run_blur_diagnostics31.sh <dataset_dir>

Generate MetaCam blur diagnostics from existing COLMAP/FastGS ablation outputs.

Default input:
  <dataset_dir>/outputs/3dgs/blur_ablation_fov_view_mapper/colmap/*
  <dataset_dir>/outputs/3dgs/blur_ablation_fov_view_mapper/fastgs/*

Default output:
  <dataset_dir>/outputs/3dgs/blur_ablation_fov_view_mapper/diagnostics

Environment:
  EXPERIMENT_ROOT       override ablation root
  DIAGNOSTICS_OUTPUT    override diagnostics output directory
  DIAG_EXPERIMENTS      comma-separated experiment names; default: all available
  DIAG_MAX_IMAGES       default: 12
  DIAG_RENDER_FASTGS    set to 0 to skip FastGS subset rendering; default: 1
  FASTGS_ROOT           default: <repo>/third_party/FastGS
  FASTGS_VENV           default: <FASTGS_ROOT>/.venv
  GPU                   default: 0
  FORCE                 set to 1 to rebuild diagnostics outputs
USAGE
}

log() {
  printf '[metacam-diagnostics] %s\n' "$*"
}

die() {
  printf '[metacam-diagnostics] ERROR: %s\n' "$*" >&2
  exit 1
}

resolve_path() {
  python3 -c 'import pathlib, sys; print(pathlib.Path(sys.argv[1]).expanduser().resolve())' "$1"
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

THREEDGS_DIR="${THREEDGS_DIR:-${DATASET_DIR}/outputs/3dgs}"
EXPERIMENT_ROOT="${EXPERIMENT_ROOT:-${THREEDGS_DIR}/blur_ablation_fov_view_mapper}"
DIAGNOSTICS_OUTPUT="${DIAGNOSTICS_OUTPUT:-${EXPERIMENT_ROOT}/diagnostics}"
DIAG_EXPERIMENTS="${DIAG_EXPERIMENTS:-}"
DIAG_MAX_IMAGES="${DIAG_MAX_IMAGES:-12}"
DIAG_RENDER_FASTGS="${DIAG_RENDER_FASTGS:-1}"
FASTGS_ROOT="${FASTGS_ROOT:-${REPO_ROOT}/third_party/FastGS}"
FASTGS_VENV="${FASTGS_VENV:-${FASTGS_ROOT}/.venv}"
GPU="${GPU:-0}"
FORCE="${FORCE:-0}"

PYTHON_BIN="${FASTGS_VENV}/bin/python"
DIAG_SCRIPT="${REPO_ROOT}/scripts/metacam/blur_diagnostics.py"
FASTGS_SUBSET_RENDER_SCRIPT="${REPO_ROOT}/scripts/metacam/render_fastgs_subset.py"
SUMMARY_SCRIPT="${REPO_ROOT}/scripts/metacam/summarize_blur_ablation.py"

[[ -d "${EXPERIMENT_ROOT}/colmap" ]] || die "Missing COLMAP ablation root: ${EXPERIMENT_ROOT}/colmap"
[[ -f "$DIAG_SCRIPT" ]] || die "Missing diagnostics script: $DIAG_SCRIPT"
[[ -x "$PYTHON_BIN" ]] || PYTHON_BIN="python3"

if [[ "$FORCE" == "1" ]]; then
  rm -rf "$DIAGNOSTICS_OUTPUT"
fi
mkdir -p "$DIAGNOSTICS_OUTPUT"

log "dataset: $DATASET_DIR"
log "experiment root: $EXPERIMENT_ROOT"
log "diagnostics output: $DIAGNOSTICS_OUTPUT"
log "max images per experiment: $DIAG_MAX_IMAGES"

log "Generating COLMAP reprojection overlays"
"$PYTHON_BIN" "$DIAG_SCRIPT" \
  --experiment-root "$EXPERIMENT_ROOT" \
  --output "$DIAGNOSTICS_OUTPUT" \
  --dataset-dir "$DATASET_DIR" \
  --max-images "$DIAG_MAX_IMAGES" \
  --experiments "$DIAG_EXPERIMENTS" \
  --mode colmap

render_fastgs_model() {
  local experiment="$1"
  local model_dir="${EXPERIMENT_ROOT}/fastgs/${experiment}/runs/fastgs_colmap_sparse"
  local render_dir="${model_dir}/train/ours_30000/renders"
  if [[ ! -d "$model_dir" ]]; then
    return 0
  fi
  if [[ -d "$render_dir" && "$FORCE" != "1" ]]; then
    log "Reusing FastGS renders: $experiment"
    return 0
  fi
  if [[ ! -f "${model_dir}/point_cloud/iteration_30000/point_cloud.ply" ]]; then
    log "Skipping FastGS render, missing iteration_30000: $experiment"
    return 0
  fi
  [[ -f "$FASTGS_SUBSET_RENDER_SCRIPT" ]] || die "Missing FastGS subset renderer: $FASTGS_SUBSET_RENDER_SCRIPT"
  log "Rendering FastGS train-view subset: $experiment"
  CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON_BIN" "$FASTGS_SUBSET_RENDER_SCRIPT" \
    --fastgs-root "$FASTGS_ROOT" \
    --model-path "$model_dir" \
    --output "${DIAGNOSTICS_OUTPUT}/fastgs_train_render_compare/${experiment}" \
    --iteration 30000 \
    --max-images "$DIAG_MAX_IMAGES" \
    --quiet
}

if [[ "$DIAG_RENDER_FASTGS" == "1" && -d "${EXPERIMENT_ROOT}/fastgs" ]]; then
  if [[ -n "$DIAG_EXPERIMENTS" ]]; then
    IFS=',' read -r -a experiments <<< "$DIAG_EXPERIMENTS"
  else
    mapfile -t experiments < <(find "${EXPERIMENT_ROOT}/fastgs" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' | sort)
  fi
  for experiment in "${experiments[@]}"; do
    render_fastgs_model "$experiment"
  done
fi

log "Generating FastGS render comparison sheets"
"$PYTHON_BIN" "$DIAG_SCRIPT" \
  --experiment-root "$EXPERIMENT_ROOT" \
  --output "$DIAGNOSTICS_OUTPUT" \
  --dataset-dir "$DATASET_DIR" \
  --max-images "$DIAG_MAX_IMAGES" \
  --experiments "$DIAG_EXPERIMENTS" \
  --mode fastgs

log "Writing diagnostics summary"
"$PYTHON_BIN" "$DIAG_SCRIPT" \
  --experiment-root "$EXPERIMENT_ROOT" \
  --output "$DIAGNOSTICS_OUTPUT" \
  --dataset-dir "$DATASET_DIR" \
  --max-images "$DIAG_MAX_IMAGES" \
  --experiments "$DIAG_EXPERIMENTS" \
  --mode summary

if [[ -f "$SUMMARY_SCRIPT" ]]; then
  log "Refreshing ablation summary"
  python3 "$SUMMARY_SCRIPT" --dataset-dir "$DATASET_DIR" --experiment-root "$EXPERIMENT_ROOT" || true
fi

log "done"
log "Diagnostics summary: ${DIAGNOSTICS_OUTPUT}/diagnostics_summary.md"
