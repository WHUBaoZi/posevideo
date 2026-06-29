#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

usage() {
  cat >&2 <<'USAGE'
Usage:
  scripts/run_posevideo_3dgs.sh <posevideo_capture_dir> [output_root]

Run the complete PoseVideo pipeline:
  4K video + ARCore pose -> adaptive keyframes -> COLMAP BA -> Splatfacto -> PLY

Arguments:
  posevideo_capture_dir   raw PoseVideo_YYYYMMDD_HHMMSS directory
  output_root             optional; default: <capture>/outputs/posevideo_3dgs

Output layout:
  <output_root>/dataset/                 extracted images and ARCore poses
  <output_root>/colmap/                  refined COLMAP model and sparse PLY
  <output_root>/splatfacto/              checkpoints, logs, and exported splat
  <output_root>/splatfacto_splat.ply     fixed final PLY symlink
  <output_root>/pipeline_summary.json    inputs, outputs, and COLMAP metrics

Environment:
  GPU=0                       CUDA device used by Splatfacto
  SPLATFACTO_ITERATIONS=30000 training iterations
  SPLATFACTO_METHOD=splatfacto
  SPLATFACTO_EXTRA_ARGS=...   default quits viewer after training
  CAMERA_MODEL=OPENCV         OPENCV or PINHOLE
  MATCHER=pose_guided         pose_guided, sequential, exhaustive, or auto
  COLMAP_NUM_THREADS=16       bound CPU SIFT memory usage
  COLMAP_SIFT_MAX_IMAGE_SIZE=2000  SIFT-only working resolution; training stays 4K
  COLMAP_SIFT_PEAK_THRESHOLD=0.00075 recover detail after SIFT downscaling
  POSE_TEMPORAL_NEIGHBORS=12 initial temporal matching radius
  POSE_SPATIAL_NEIGHBORS=20  nearest ARCore spatial neighbors within 2m
  POSE_RETRY_TEMPORAL_NEIGHBORS=30 expanded retry radius
  POSE_RETRY_SPATIAL_NEIGHBORS=40  expanded retry neighbors within 4m
  MIN_TRANSLATION_M=0.03      keyframe translation threshold
  MIN_ROTATION_DEG=3          keyframe rotation threshold
  MAX_INTERVAL_SEC=0.5        longest keyframe interval
  SHARPNESS_WINDOW_SEC=0.1    nearby sharp-frame search window
  MAX_POSE_STEP_TRANSLATION_M=0.35  ARCore relocalization threshold
  MAX_POSE_STEP_ROTATION_DEG=18     ARCore relocalization threshold
  FORCE=1                     delete and rebuild each enabled stage
  SKIP_PREPARE=1              reuse PREPARED_DATASET
  SKIP_COLMAP=1               reuse COLMAP_OUTPUT
  SKIP_TRAIN=1                stop after validating COLMAP input

Path overrides:
  PREPARED_DATASET=...        default: <output_root>/dataset
  COLMAP_OUTPUT=...           default: <output_root>/colmap
  SPLATFACTO_OUTPUT=...       default: <output_root>/splatfacto
  FINAL_PLY=...               default: <output_root>/splatfacto_splat.ply
USAGE
}

log() {
  printf '[posevideo-3dgs] %s\n' "$*"
}

die() {
  printf '[posevideo-3dgs] ERROR: %s\n' "$*" >&2
  exit 1
}

resolve_path() {
  python3 -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).expanduser().resolve())' "$1"
}

require_path() {
  [[ -e "$1" ]] || die "Missing required path: $1"
}

if [[ $# -eq 1 && "$1" =~ ^(-h|--help)$ ]]; then
  usage
  exit 0
fi
if [[ $# -lt 1 || $# -gt 2 ]]; then
  usage
  exit 1
fi

CAPTURE_DIR="$(resolve_path "$1")"
[[ -d "$CAPTURE_DIR" ]] || die "Capture directory does not exist: $CAPTURE_DIR"

if [[ $# -eq 2 ]]; then
  OUTPUT_ROOT="$(resolve_path "$2")"
else
  OUTPUT_ROOT="$(resolve_path "${CAPTURE_DIR}/outputs/posevideo_3dgs")"
fi

PREPARED_DATASET="$(resolve_path "${PREPARED_DATASET:-${OUTPUT_ROOT}/dataset}")"
COLMAP_OUTPUT="$(resolve_path "${COLMAP_OUTPUT:-${OUTPUT_ROOT}/colmap}")"
SPLATFACTO_OUTPUT="$(resolve_path "${SPLATFACTO_OUTPUT:-${OUTPUT_ROOT}/splatfacto}")"
FINAL_PLY="$(resolve_path "${FINAL_PLY:-${OUTPUT_ROOT}/splatfacto_splat.ply}")"

GPU="${GPU:-0}"
SPLATFACTO_ITERATIONS="${SPLATFACTO_ITERATIONS:-30000}"
SPLATFACTO_METHOD="${SPLATFACTO_METHOD:-splatfacto}"
SPLATFACTO_EXTRA_ARGS="${SPLATFACTO_EXTRA_ARGS:---viewer.quit-on-train-completion True}"
MATCHER="${MATCHER:-pose_guided}"
FORCE="${FORCE:-0}"
SKIP_PREPARE="${SKIP_PREPARE:-0}"
SKIP_COLMAP="${SKIP_COLMAP:-0}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"

mkdir -p "$OUTPUT_ROOT"

log "capture: $CAPTURE_DIR"
log "output root: $OUTPUT_ROOT"
log "dataset: $PREPARED_DATASET"
log "COLMAP: $COLMAP_OUTPUT"
log "Splatfacto: $SPLATFACTO_OUTPUT"

if [[ "$SKIP_PREPARE" != "1" ]]; then
  log "stage 1/3: preparing synchronized 4K keyframes"
  POSEVIDEO_OUTPUT="$PREPARED_DATASET" \
    FORCE="$FORCE" \
    "${SCRIPT_DIR}/run_posevideo_prepare.sh" "$CAPTURE_DIR"
else
  log "stage 1/3: skipped"
fi
require_path "$PREPARED_DATASET/images"
require_path "$PREPARED_DATASET/transforms.json"
require_path "$PREPARED_DATASET/metadata.json"

if [[ "$SKIP_COLMAP" != "1" ]]; then
  log "stage 2/3: COLMAP triangulation and bundle adjustment"
  ARCORE_COLMAP_OUTPUT="$COLMAP_OUTPUT" \
    MATCHER="$MATCHER" \
    FORCE="$FORCE" \
    "${SCRIPT_DIR}/run_arcore_colmap.sh" "$PREPARED_DATASET"
else
  log "stage 2/3: skipped"
fi
require_path "$COLMAP_OUTPUT/sparse/0/images.bin"
require_path "$COLMAP_OUTPUT/sparse_points.ply"
require_path "$COLMAP_OUTPUT/reports/colmap_quality_report.json"
require_path "$COLMAP_OUTPUT/reports/colmap_quality_gate.json"

QUALITY_GATE_PASSED="$(python3 -c 'import json,sys; print(str(json.load(open(sys.argv[1]))["passed"]).lower())' \
  "$COLMAP_OUTPUT/reports/colmap_quality_gate.json")"
[[ "$QUALITY_GATE_PASSED" == "true" ]] || die "COLMAP quality gate failed; refusing to start GS"

if [[ "$SKIP_TRAIN" == "1" ]]; then
  log "stage 3/3: skipped; COLMAP dataset validation complete"
  exit 0
fi

log "stage 3/3: Splatfacto training and PLY export"
COLMAP_DATASET="$COLMAP_OUTPUT" \
  SPLATFACTO_OUTPUT="$SPLATFACTO_OUTPUT" \
  SPLATFACTO_METHOD="$SPLATFACTO_METHOD" \
  SPLATFACTO_ITERATIONS="$SPLATFACTO_ITERATIONS" \
  SPLATFACTO_EXTRA_ARGS="$SPLATFACTO_EXTRA_ARGS" \
  GPU="$GPU" \
  FORCE="$FORCE" \
  "${SCRIPT_DIR}/run_arcore_splatfacto.sh" "$PREPARED_DATASET"

EXPORTED_PLY="${SPLATFACTO_OUTPUT}/exports/splatfacto_splat.ply"
require_path "$EXPORTED_PLY"
mkdir -p "$(dirname "$FINAL_PLY")"
ln -sfn "$EXPORTED_PLY" "$FINAL_PLY"

python3 - "$CAPTURE_DIR" "$OUTPUT_ROOT" "$PREPARED_DATASET" "$COLMAP_OUTPUT" \
  "$SPLATFACTO_OUTPUT" "$FINAL_PLY" "$GPU" "$SPLATFACTO_ITERATIONS" <<'PY'
import json
import sys
from pathlib import Path

capture, output, dataset, colmap, splatfacto, final_ply, gpu, iterations = sys.argv[1:]
quality_path = Path(colmap) / "reports" / "colmap_quality_report.json"
gate_path = Path(colmap) / "reports" / "colmap_quality_gate.json"
matching_path = Path(colmap) / "reports" / "matching_summary.json"
summary = {
    "capture_dir": capture,
    "output_root": output,
    "prepared_dataset": dataset,
    "colmap_output": colmap,
    "splatfacto_output": splatfacto,
    "final_ply": final_ply,
    "gpu": gpu,
    "splatfacto_iterations": int(iterations),
    "colmap_quality": json.loads(quality_path.read_text()),
    "colmap_quality_gate": json.loads(gate_path.read_text()),
}
if matching_path.is_file():
    summary["colmap_matching"] = json.loads(matching_path.read_text())
path = Path(output) / "pipeline_summary.json"
path.write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
PY

log "done"
log "final PLY: $FINAL_PLY"
