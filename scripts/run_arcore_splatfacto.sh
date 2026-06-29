#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

usage() {
  cat >&2 <<USAGE
Usage: scripts/run_arcore_splatfacto.sh <phone_capture_dataset_dir>

Train Nerfstudio Splatfacto from a PoseFrame/PoseVideo COLMAP-refined dataset.

Default input:
  <phone_capture_dataset_dir>/outputs/colmap_refined

Default output:
  <phone_capture_dataset_dir>/outputs/splatfacto_colmap_refined

Environment:
  COLMAP_DATASET             override refined COLMAP dataset
  SPLATFACTO_OUTPUT          override output directory
  SPLATFACTO_METHOD          splatfacto or splatfacto-big; default: splatfacto
  SPLATFACTO_ITERATIONS      default: 30000
  SPLATFACTO_EXTRA_ARGS      extra args appended to ns-train
  NERFSTUDIO_ROOT            default: <repo>/third_party/nerfstudio
  NERFSTUDIO_VENV            default: <NERFSTUDIO_ROOT>/.venv
  GPU                        default: 0
  SKIP_TRAIN                 set to 1 to validate inputs only
  EXPORT_ONLY                set to 1 to export latest existing run only
  FORCE                      set to 1 to rebuild output directory
USAGE
}

log() {
  printf '[arcore-splatfacto] %s\n' "$*"
}

die() {
  printf '[arcore-splatfacto] ERROR: %s\n' "$*" >&2
  exit 1
}

resolve_path() {
  python3 -c 'import pathlib, sys; print(pathlib.Path(sys.argv[1]).expanduser().resolve())' "$1"
}

require_path() {
  local path="$1"
  [[ -e "$path" ]] || die "Missing required path: $path"
}

find_latest_config() {
  find "$1" -name config.yml -type f -printf '%T@ %p\n' | sort -nr | awk 'NR==1 {print $2}'
}

if [[ $# -eq 1 && "$1" =~ ^(-h|--help)$ ]]; then
  usage
  exit 0
fi
if [[ $# -ne 1 ]]; then
  usage
  exit 1
fi

CAPTURE_DIR="$(resolve_path "$1")"
[[ -d "$CAPTURE_DIR" ]] || die "Capture directory does not exist: $CAPTURE_DIR"

COLMAP_DATASET="${COLMAP_DATASET:-${CAPTURE_DIR}/outputs/colmap_refined}"
SPLATFACTO_OUTPUT="${SPLATFACTO_OUTPUT:-${CAPTURE_DIR}/outputs/splatfacto_colmap_refined}"
SPLATFACTO_METHOD="${SPLATFACTO_METHOD:-splatfacto}"
SPLATFACTO_ITERATIONS="${SPLATFACTO_ITERATIONS:-30000}"
SPLATFACTO_EXTRA_ARGS="${SPLATFACTO_EXTRA_ARGS:-}"
NERFSTUDIO_ROOT="${NERFSTUDIO_ROOT:-${REPO_ROOT}/third_party/nerfstudio}"
NERFSTUDIO_VENV="${NERFSTUDIO_VENV:-${NERFSTUDIO_ROOT}/.venv}"
GPU="${GPU:-0}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"
EXPORT_ONLY="${EXPORT_ONLY:-0}"
FORCE="${FORCE:-0}"

case "$SPLATFACTO_METHOD" in
  splatfacto|splatfacto-big) ;;
  *) die "Invalid SPLATFACTO_METHOD=$SPLATFACTO_METHOD; expected splatfacto or splatfacto-big" ;;
esac

COLMAP_DATASET="$(resolve_path "$COLMAP_DATASET")"
SPLATFACTO_OUTPUT="$(resolve_path "$SPLATFACTO_OUTPUT")"
NS_TRAIN="${NERFSTUDIO_VENV}/bin/ns-train"
NS_EXPORT="${NERFSTUDIO_VENV}/bin/ns-export"
RUN_ROOT="${SPLATFACTO_OUTPUT}/runs"
EXPORT_DIR="${SPLATFACTO_OUTPUT}/exports"
REPORT_DIR="${SPLATFACTO_OUTPUT}/reports"
FIXED_EXPORT_PLY="${EXPORT_DIR}/splatfacto_splat.ply"

require_path "$COLMAP_DATASET/images"
require_path "$COLMAP_DATASET/sparse/0"
require_path "$COLMAP_DATASET/transforms.json"
require_path "$NS_TRAIN"
require_path "$NS_EXPORT"

if [[ "$FORCE" == "1" && "$EXPORT_ONLY" != "1" ]]; then
  rm -rf "$SPLATFACTO_OUTPUT"
fi
mkdir -p "$RUN_ROOT" "$EXPORT_DIR" "$REPORT_DIR"

log "capture: $CAPTURE_DIR"
log "COLMAP dataset: $COLMAP_DATASET"
log "output: $SPLATFACTO_OUTPUT"
log "method=$SPLATFACTO_METHOD iterations=$SPLATFACTO_ITERATIONS gpu=$GPU"

if [[ "$SKIP_TRAIN" == "1" ]]; then
  log "SKIP_TRAIN=1; input validation complete"
  exit 0
fi

if [[ "$EXPORT_ONLY" != "1" ]]; then
  TRAIN_CMD=(
    "$NS_TRAIN" "$SPLATFACTO_METHOD"
    --data "$COLMAP_DATASET"
    --output-dir "$RUN_ROOT"
    --max-num-iterations "$SPLATFACTO_ITERATIONS"
  )
  if [[ -n "$SPLATFACTO_EXTRA_ARGS" ]]; then
    # shellcheck disable=SC2206
    EXTRA_ARGS=( $SPLATFACTO_EXTRA_ARGS )
    TRAIN_CMD+=("${EXTRA_ARGS[@]}")
  fi
  log "training"
  CUDA_VISIBLE_DEVICES="$GPU" "${TRAIN_CMD[@]}" 2>&1 | tee "$REPORT_DIR/train.log"
fi

CONFIG="$(find_latest_config "$RUN_ROOT")"
[[ -n "$CONFIG" ]] || die "Could not find trained Nerfstudio config.yml under $RUN_ROOT"
log "exporting gaussian splat from $CONFIG"
rm -rf "$EXPORT_DIR/splat"
CUDA_VISIBLE_DEVICES="$GPU" "$NS_EXPORT" gaussian-splat \
  --load-config "$CONFIG" \
  --output-dir "$EXPORT_DIR/splat" \
  2>&1 | tee "$REPORT_DIR/export.log"

PLY="$(find "$EXPORT_DIR/splat" -name '*.ply' -type f -printf '%T@ %p\n' | sort -nr | awk 'NR==1 {print $2}')"
[[ -n "$PLY" ]] || die "ns-export did not produce a PLY under $EXPORT_DIR/splat"
cp "$PLY" "$FIXED_EXPORT_PLY"

python3 - <<PY
import json
from pathlib import Path
summary = {
    "capture_dir": "$CAPTURE_DIR",
    "colmap_dataset": "$COLMAP_DATASET",
    "output": "$SPLATFACTO_OUTPUT",
    "method": "$SPLATFACTO_METHOD",
    "iterations": int("$SPLATFACTO_ITERATIONS"),
    "config": "$CONFIG",
    "export_ply": "$FIXED_EXPORT_PLY",
}
Path("$REPORT_DIR/splatfacto_summary.json").write_text(json.dumps(summary, indent=2) + "\\n")
print(json.dumps(summary, indent=2))
PY

log "done"
log "PLY: $FIXED_EXPORT_PLY"
