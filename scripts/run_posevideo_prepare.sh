#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

usage() {
  cat >&2 <<USAGE
Usage: scripts/run_posevideo_prepare.sh <posevideo_capture_dir>

Validate a raw PoseVideo capture, associate MP4/Camera2/ARCore timestamps,
interpolate poses, and extract motion-aware sharp keyframes.

Default output:
  <posevideo_capture_dir>/outputs/posevideo_dataset

Environment:
  POSEVIDEO_OUTPUT          override output directory
  MIN_TRANSLATION_M         default: 0.03
  MIN_ROTATION_DEG          default: 3
  MAX_INTERVAL_SEC          default: 0.5
  SHARPNESS_WINDOW_SEC      default: 0.1
  MAX_POSE_GAP_SEC          default: 0.1
  MAX_CAMERA_DELTA_SEC      default: 0.02
  MAX_POSE_STEP_TRANSLATION_M default: 0.35
  MAX_POSE_STEP_ROTATION_DEG  default: 18
  FORCE                     set to 1 to rebuild output
USAGE
}

if [[ $# -eq 1 && "$1" =~ ^(-h|--help)$ ]]; then
  usage
  exit 0
fi
if [[ $# -ne 1 ]]; then
  usage
  exit 1
fi

CAPTURE_DIR="$(python3 -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).expanduser().resolve())' "$1")"
OUTPUT="${POSEVIDEO_OUTPUT:-${CAPTURE_DIR}/outputs/posevideo_dataset}"
FORCE="${FORCE:-0}"

[[ -d "$CAPTURE_DIR" ]] || { echo "ERROR: missing capture directory: $CAPTURE_DIR" >&2; exit 1; }
command -v ffprobe >/dev/null || { echo "ERROR: ffprobe is required" >&2; exit 1; }

python3 "${REPO_ROOT}/scripts/metacam/check_posevideo_capture.py" "$CAPTURE_DIR"

ARGS=(
  "$CAPTURE_DIR"
  --output "$OUTPUT"
  --min-translation "${MIN_TRANSLATION_M:-0.03}"
  --min-rotation "${MIN_ROTATION_DEG:-3}"
  --max-interval "${MAX_INTERVAL_SEC:-0.5}"
  --sharpness-window "${SHARPNESS_WINDOW_SEC:-0.1}"
  --max-pose-gap "${MAX_POSE_GAP_SEC:-0.1}"
  --max-camera-delta "${MAX_CAMERA_DELTA_SEC:-0.02}"
  --max-pose-step-translation "${MAX_POSE_STEP_TRANSLATION_M:-0.35}"
  --max-pose-step-rotation "${MAX_POSE_STEP_ROTATION_DEG:-18}"
)
if [[ "$FORCE" == "1" ]]; then
  ARGS+=(--force)
fi

python3 "${REPO_ROOT}/scripts/metacam/prepare_posevideo_dataset.py" "${ARGS[@]}"
python3 "${REPO_ROOT}/scripts/metacam/check_capture_dataset.py" "$OUTPUT"

printf '[posevideo-prepare] dataset: %s\n' "$OUTPUT"
printf '[posevideo-prepare] next: FORCE=1 scripts/run_arcore_colmap.sh "%s"\n' "$OUTPUT"
