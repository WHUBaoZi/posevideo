#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

usage() {
  cat >&2 <<USAGE
Usage: scripts/run_arcore_colmap.sh <phone_capture_dataset_dir>

Refine ARCore/Camera2 phone poses with COLMAP triangulation and bundle adjustment.

Expected PoseFrame or prepared PoseVideo input:
  <phone_capture_dataset_dir>/images
  <phone_capture_dataset_dir>/transforms.json
  <phone_capture_dataset_dir>/metadata.json

Default output:
  <phone_capture_dataset_dir>/outputs/colmap_refined

Environment:
  ARCORE_COLMAP_OUTPUT       override output directory
  CAMERA_MODEL               OPENCV or PINHOLE; default: OPENCV
  MATCHER                    auto, pose_guided, sequential, exhaustive; default: auto
  COLMAP_BIN                 default: colmap
  COLMAP_USE_GPU             default: 0
  COLMAP_NUM_THREADS         CPU feature/matching threads; default: 16
  COLMAP_SIFT_MAX_IMAGE_SIZE SIFT working resolution; default: 2000
  COLMAP_SIFT_FIRST_OCTAVE   default: 0
  COLMAP_SIFT_MAX_NUM_FEATURES default: 8192
  COLMAP_SIFT_PEAK_THRESHOLD  default: 0.00075 for downscaled 4K inputs
  POSE_TEMPORAL_NEIGHBORS    initial temporal radius; default: 12
  POSE_SPATIAL_NEIGHBORS     initial spatial neighbors; default: 20
  POSE_SPATIAL_RADIUS_M      initial spatial radius; default: 2
  POSE_RETRY_TEMPORAL_NEIGHBORS expanded radius; default: 30
  POSE_RETRY_SPATIAL_NEIGHBORS  expanded neighbors; default: 40
  POSE_RETRY_SPATIAL_RADIUS_M   expanded radius; default: 4
  COLMAP_MIN_POINTS          quality gate base; default: 10000
  COLMAP_MIN_POINTS_PER_IMAGE quality gate multiplier; default: 150
  COLMAP_MIN_TRACK_LENGTH    quality gate; default: 3.0
  COLMAP_MIN_OBS_PER_IMAGE   quality gate; default: 800
  COLMAP_MAX_REPROJECTION_PX quality gate; default: 2.5
  REFINE_FOCAL_LENGTH        default: 1
  REFINE_PRINCIPAL_POINT     default: 0
  REFINE_EXTRA_PARAMS        default: 1 for OPENCV, 0 for PINHOLE
  FORCE                      set to 1 to rebuild output
USAGE
}

log() {
  printf '[arcore-colmap] %s\n' "$*"
}

die() {
  printf '[arcore-colmap] ERROR: %s\n' "$*" >&2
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

CAPTURE_DIR="$(resolve_path "$1")"
[[ -d "$CAPTURE_DIR" ]] || die "Capture directory does not exist: $CAPTURE_DIR"

IMAGES_SRC="${CAPTURE_DIR}/images"
TRANSFORMS="${CAPTURE_DIR}/transforms.json"
METADATA="${CAPTURE_DIR}/metadata.json"
OUTPUT="${ARCORE_COLMAP_OUTPUT:-${CAPTURE_DIR}/outputs/colmap_refined}"
CAMERA_MODEL="${CAMERA_MODEL:-OPENCV}"
MATCHER="${MATCHER:-auto}"
COLMAP_BIN="${COLMAP_BIN:-colmap}"
COLMAP_USE_GPU="${COLMAP_USE_GPU:-0}"
COLMAP_NUM_THREADS="${COLMAP_NUM_THREADS:-16}"
COLMAP_SIFT_MAX_IMAGE_SIZE="${COLMAP_SIFT_MAX_IMAGE_SIZE:-2000}"
COLMAP_SIFT_FIRST_OCTAVE="${COLMAP_SIFT_FIRST_OCTAVE:-0}"
COLMAP_SIFT_MAX_NUM_FEATURES="${COLMAP_SIFT_MAX_NUM_FEATURES:-8192}"
COLMAP_SIFT_PEAK_THRESHOLD="${COLMAP_SIFT_PEAK_THRESHOLD:-0.00075}"
POSE_TEMPORAL_NEIGHBORS="${POSE_TEMPORAL_NEIGHBORS:-12}"
POSE_SPATIAL_NEIGHBORS="${POSE_SPATIAL_NEIGHBORS:-20}"
POSE_SPATIAL_RADIUS_M="${POSE_SPATIAL_RADIUS_M:-2}"
POSE_RETRY_TEMPORAL_NEIGHBORS="${POSE_RETRY_TEMPORAL_NEIGHBORS:-30}"
POSE_RETRY_SPATIAL_NEIGHBORS="${POSE_RETRY_SPATIAL_NEIGHBORS:-40}"
POSE_RETRY_SPATIAL_RADIUS_M="${POSE_RETRY_SPATIAL_RADIUS_M:-4}"
COLMAP_MIN_POINTS="${COLMAP_MIN_POINTS:-10000}"
COLMAP_MIN_POINTS_PER_IMAGE="${COLMAP_MIN_POINTS_PER_IMAGE:-150}"
COLMAP_MIN_TRACK_LENGTH="${COLMAP_MIN_TRACK_LENGTH:-3.0}"
COLMAP_MIN_OBS_PER_IMAGE="${COLMAP_MIN_OBS_PER_IMAGE:-800}"
COLMAP_MAX_REPROJECTION_PX="${COLMAP_MAX_REPROJECTION_PX:-2.5}"
REFINE_FOCAL_LENGTH="${REFINE_FOCAL_LENGTH:-1}"
REFINE_PRINCIPAL_POINT="${REFINE_PRINCIPAL_POINT:-0}"
if [[ "$CAMERA_MODEL" == "OPENCV" ]]; then
  REFINE_EXTRA_PARAMS="${REFINE_EXTRA_PARAMS:-1}"
else
  REFINE_EXTRA_PARAMS="${REFINE_EXTRA_PARAMS:-0}"
fi
FORCE="${FORCE:-0}"

case "$CAMERA_MODEL" in
  OPENCV|PINHOLE) ;;
  *) die "Invalid CAMERA_MODEL=$CAMERA_MODEL; expected OPENCV or PINHOLE" ;;
esac
case "$MATCHER" in
  auto|pose_guided|exhaustive|sequential) ;;
  *) die "Invalid MATCHER=$MATCHER; expected auto, pose_guided, exhaustive, or sequential" ;;
esac

require_path "$IMAGES_SRC"
require_path "$TRANSFORMS"
require_path "$METADATA"
command -v "$COLMAP_BIN" >/dev/null 2>&1 || die "COLMAP_BIN not found: $COLMAP_BIN"

CHECK_SCRIPT="${REPO_ROOT}/scripts/metacam/check_capture_dataset.py"
HELPER="${REPO_ROOT}/scripts/metacam/arcore_to_colmap.py"
PREPARE_NS="${REPO_ROOT}/scripts/metacam/prepare_splatfacto_dataset.py"
PAIR_HELPER="${REPO_ROOT}/scripts/metacam/generate_pose_guided_pairs.py"
QUALITY_HELPER="${REPO_ROOT}/scripts/metacam/check_colmap_quality.py"
require_path "$CHECK_SCRIPT"
require_path "$HELPER"
require_path "$PREPARE_NS"
require_path "$PAIR_HELPER"
require_path "$QUALITY_HELPER"

if [[ -d "$OUTPUT" && "$FORCE" != "1" ]]; then
  die "Output exists: $OUTPUT (set FORCE=1 to rebuild)"
fi
if [[ "$FORCE" == "1" ]]; then
  rm -rf "$OUTPUT"
fi

IMAGES_OUT="${OUTPUT}/images"
DATABASE="${OUTPUT}/database.db"
SPARSE_INIT_TXT="${OUTPUT}/sparse_init_text"
SPARSE_INIT_BIN="${OUTPUT}/sparse_init"
SPARSE_REFINED="${OUTPUT}/sparse/0"
REPORTS="${OUTPUT}/reports"
LOGS="${OUTPUT}/logs"
ATTEMPTS="${OUTPUT}/attempts"

mkdir -p "$OUTPUT" "$REPORTS" "$LOGS" "$ATTEMPTS"

log "checking phone pose/image dataset"
python3 "$CHECK_SCRIPT" "$CAPTURE_DIR" | tee "$REPORTS/phone_capture_check.txt"

log "linking images"
python3 "$HELPER" copy-images --images "$IMAGES_SRC" --output "$IMAGES_OUT"

CAMERA_PARAMS="$(python3 "$HELPER" camera-params --transforms "$TRANSFORMS" --camera-model "$CAMERA_MODEL")"
IMAGE_COUNT="$(find "$IMAGES_OUT" -maxdepth 1 \( -type f -o -type l \) | wc -l)"
if [[ "$MATCHER" == "auto" ]]; then
  if (( IMAGE_COUNT <= 500 )); then
    MATCHER="exhaustive"
  else
    MATCHER="sequential"
  fi
fi

log "feature extraction: camera_model=$CAMERA_MODEL images=$IMAGE_COUNT"
"$COLMAP_BIN" feature_extractor \
  --database_path "$DATABASE" \
  --image_path "$IMAGES_OUT" \
  --ImageReader.single_camera 1 \
  --ImageReader.camera_model "$CAMERA_MODEL" \
  --ImageReader.camera_params "$CAMERA_PARAMS" \
  --SiftExtraction.use_gpu "$COLMAP_USE_GPU" \
  --SiftExtraction.num_threads "$COLMAP_NUM_THREADS" \
  --SiftExtraction.max_image_size "$COLMAP_SIFT_MAX_IMAGE_SIZE" \
  --SiftExtraction.first_octave "$COLMAP_SIFT_FIRST_OCTAVE" \
  --SiftExtraction.max_num_features "$COLMAP_SIFT_MAX_NUM_FEATURES" \
  --SiftExtraction.peak_threshold "$COLMAP_SIFT_PEAK_THRESHOLD" \
  >"$LOGS/feature_extractor.log" 2>&1

log "matching: $MATCHER"
MATCH_START_NS="$(date +%s%N)"
if [[ "$MATCHER" == "pose_guided" ]]; then
  INITIAL_PAIRS="$REPORTS/pose_guided_pairs_initial.txt"
  python3 "$PAIR_HELPER" \
    --transforms "$TRANSFORMS" \
    --output "$INITIAL_PAIRS" \
    --report "$REPORTS/pose_guided_pairs_initial.json" \
    --temporal-overlap "$POSE_TEMPORAL_NEIGHBORS" \
    --spatial-neighbors "$POSE_SPATIAL_NEIGHBORS" \
    --max-distance "$POSE_SPATIAL_RADIUS_M" \
    >"$LOGS/pose_guided_pairs_initial.log"
  "$COLMAP_BIN" matches_importer \
    --database_path "$DATABASE" \
    --match_list_path "$INITIAL_PAIRS" \
    --match_type pairs \
    --SiftMatching.use_gpu "$COLMAP_USE_GPU" \
    --SiftMatching.num_threads "$COLMAP_NUM_THREADS" \
    >"$LOGS/pose_guided_matcher_initial.log" 2>&1
elif [[ "$MATCHER" == "exhaustive" ]]; then
  "$COLMAP_BIN" exhaustive_matcher \
    --database_path "$DATABASE" \
    --SiftMatching.use_gpu "$COLMAP_USE_GPU" \
    --SiftMatching.num_threads "$COLMAP_NUM_THREADS" \
    >"$LOGS/exhaustive_matcher.log" 2>&1
else
  "$COLMAP_BIN" sequential_matcher \
    --database_path "$DATABASE" \
    --SiftMatching.use_gpu "$COLMAP_USE_GPU" \
    --SiftMatching.num_threads "$COLMAP_NUM_THREADS" \
    >"$LOGS/sequential_matcher.log" 2>&1
fi
MATCH_END_NS="$(date +%s%N)"
python3 - "$MATCHER" "$MATCH_START_NS" "$MATCH_END_NS" "$REPORTS/matching_timing_initial.json" <<'PY'
import json, sys
matcher, start, end, output = sys.argv[1:]
report = {"matcher": matcher, "elapsed_seconds": (int(end) - int(start)) / 1e9}
open(output, "w", encoding="utf-8").write(json.dumps(report, indent=2) + "\n")
PY

log "writing ARCore pose prior as COLMAP text model"
python3 "$HELPER" write-init \
  --transforms "$TRANSFORMS" \
  --database "$DATABASE" \
  --output "$SPARSE_INIT_TXT" \
  --camera-model "$CAMERA_MODEL" \
  >"$REPORTS/sparse_init_summary.json"

mkdir -p "$SPARSE_INIT_BIN"
"$COLMAP_BIN" model_converter \
  --input_path "$SPARSE_INIT_TXT" \
  --output_path "$SPARSE_INIT_BIN" \
  --output_type BIN \
  >"$LOGS/model_converter_init.log" 2>&1

run_attempt() {
  local label="$1"
  local root="$ATTEMPTS/$label"
  local triangulated="$root/triangulated"
  local refined="$root/refined"
  local refined_txt="$root/refined_txt"
  local transforms_refined="$root/transforms_refined.json"
  local analyzer="$root/model_analyzer.txt"
  local quality="$root/colmap_quality_report.json"
  local gate="$root/colmap_quality_gate.json"

  rm -rf "$root"
  mkdir -p "$triangulated" "$refined" "$refined_txt"
  log "triangulating and BA: $label"
  "$COLMAP_BIN" point_triangulator \
    --database_path "$DATABASE" --image_path "$IMAGES_OUT" \
    --input_path "$SPARSE_INIT_BIN" --output_path "$triangulated" \
    >"$LOGS/point_triangulator_${label}.log" 2>&1 || return 2
  "$COLMAP_BIN" bundle_adjuster \
    --input_path "$triangulated" --output_path "$refined" \
    --BundleAdjustment.refine_focal_length "$REFINE_FOCAL_LENGTH" \
    --BundleAdjustment.refine_principal_point "$REFINE_PRINCIPAL_POINT" \
    --BundleAdjustment.refine_extra_params "$REFINE_EXTRA_PARAMS" \
    >"$LOGS/bundle_adjuster_${label}.log" 2>&1 || return 2
  "$COLMAP_BIN" model_analyzer --path "$refined" >"$analyzer" 2>&1 || return 2
  "$COLMAP_BIN" model_converter --input_path "$refined" --output_path "$refined_txt" \
    --output_type TXT >"$LOGS/model_converter_${label}.log" 2>&1 || return 2
  python3 "$HELPER" write-refined-transforms \
    --cameras "$refined_txt/cameras.txt" --images "$refined_txt/images.txt" \
    --output "$transforms_refined" >"$root/transforms_refined_summary.json" || return 2
  python3 "$HELPER" pose-delta --original "$TRANSFORMS" --refined "$transforms_refined" \
    --output "$root/pose_delta_after_ba.json" >"$LOGS/pose_delta_${label}.log" || return 2
  python3 "$HELPER" quality-report --model-analyzer "$analyzer" \
    --pose-delta "$root/pose_delta_after_ba.json" --output "$quality" \
    >"$LOGS/quality_${label}.log" || return 2
  python3 "$QUALITY_HELPER" --quality-report "$quality" --output "$gate" \
    --image-count "$IMAGE_COUNT" --min-points "$COLMAP_MIN_POINTS" \
    --min-points-per-image "$COLMAP_MIN_POINTS_PER_IMAGE" \
    --min-track-length "$COLMAP_MIN_TRACK_LENGTH" \
    --min-observations-per-image "$COLMAP_MIN_OBS_PER_IMAGE" \
    --max-reprojection-error "$COLMAP_MAX_REPROJECTION_PX" \
    >"$LOGS/quality_gate_${label}.log"
}

write_matching_summary() {
  local selected="$1"
  python3 - "$MATCHER" "$selected" "$REPORTS" <<'PY'
import json, sys
from pathlib import Path
matcher, selected, reports_dir = sys.argv[1:]
reports = Path(reports_dir)
summary = {"matcher": matcher, "selected_attempt": selected}
for name in ("pose_guided_pairs_initial.json", "pose_guided_pairs_expanded.json",
             "matching_timing_initial.json", "matching_timing_expanded.json"):
    path = reports / name
    if path.is_file():
        summary[name.removesuffix(".json")] = json.loads(path.read_text())
(reports / "matching_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
PY
}

publish_attempt_reports() {
  local label="$1"
  cp "$ATTEMPTS/$label/colmap_quality_report.json" "$REPORTS/colmap_quality_report.json"
  cp "$ATTEMPTS/$label/colmap_quality_gate.json" "$REPORTS/colmap_quality_gate.json"
  cp "$ATTEMPTS/$label/pose_delta_after_ba.json" "$REPORTS/pose_delta_after_ba.json"
  cp "$ATTEMPTS/$label/model_analyzer.txt" "$REPORTS/model_analyzer.txt"
  write_matching_summary "$label"
}

SELECTED_ATTEMPT="initial"
if run_attempt initial; then
  log "initial COLMAP model passed the quality gate"
else
  ATTEMPT_STATUS=$?
  if [[ "$ATTEMPT_STATUS" -ne 1 ]]; then
    die "initial COLMAP reconstruction failed; see $LOGS"
  fi
  if [[ "$MATCHER" != "pose_guided" ]]; then
    publish_attempt_reports initial
    die "$MATCHER model failed the quality gate; no implicit exhaustive fallback"
  fi
  log "initial model missed the gate; expanding pose-guided neighbors once"
  EXPANDED_PAIRS="$REPORTS/pose_guided_pairs_expanded.txt"
  python3 "$PAIR_HELPER" \
    --transforms "$TRANSFORMS" --existing-pairs "$INITIAL_PAIRS" \
    --output-new-only \
    --output "$EXPANDED_PAIRS" --report "$REPORTS/pose_guided_pairs_expanded.json" \
    --temporal-overlap "$POSE_RETRY_TEMPORAL_NEIGHBORS" \
    --spatial-neighbors "$POSE_RETRY_SPATIAL_NEIGHBORS" \
    --max-distance "$POSE_RETRY_SPATIAL_RADIUS_M" \
    >"$LOGS/pose_guided_pairs_expanded.log"
  MATCH_START_NS="$(date +%s%N)"
  "$COLMAP_BIN" matches_importer \
    --database_path "$DATABASE" --match_list_path "$EXPANDED_PAIRS" --match_type pairs \
    --SiftMatching.use_gpu "$COLMAP_USE_GPU" --SiftMatching.num_threads "$COLMAP_NUM_THREADS" \
    >"$LOGS/pose_guided_matcher_expanded.log" 2>&1
  MATCH_END_NS="$(date +%s%N)"
  python3 - "$MATCH_START_NS" "$MATCH_END_NS" "$REPORTS/matching_timing_expanded.json" <<'PY'
import json, sys
start, end, output = sys.argv[1:]
open(output, "w", encoding="utf-8").write(json.dumps({
    "matcher": "pose_guided_expanded", "elapsed_seconds": (int(end) - int(start)) / 1e9
}, indent=2) + "\n")
PY
  if run_attempt expanded; then
    SELECTED_ATTEMPT="expanded"
    log "expanded COLMAP model passed the quality gate"
  else
    ATTEMPT_STATUS=$?
    if [[ "$ATTEMPT_STATUS" -eq 1 ]]; then
      publish_attempt_reports expanded
      die "expanded pose-guided model still failed the quality gate; see $ATTEMPTS/expanded/colmap_quality_gate.json"
    fi
    die "expanded COLMAP reconstruction failed; see $LOGS"
  fi
fi

mkdir -p "$(dirname "$SPARSE_REFINED")"
rm -rf "$SPARSE_REFINED"
cp -a "$ATTEMPTS/$SELECTED_ATTEMPT/refined" "$SPARSE_REFINED"

log "exporting refined model"
REFINED_TXT="${REPORTS}/sparse_refined_txt"
mkdir -p "$REFINED_TXT"
"$COLMAP_BIN" model_converter \
  --input_path "$SPARSE_REFINED" \
  --output_path "$REFINED_TXT" \
  --output_type TXT \
  >"$LOGS/model_converter_refined_txt.log" 2>&1

"$COLMAP_BIN" model_analyzer \
  --path "$SPARSE_REFINED" \
  >"$REPORTS/model_analyzer.txt" 2>&1 || true

SPARSE_PLY="${OUTPUT}/sparse_points.ply"
"$COLMAP_BIN" model_converter \
  --input_path "$SPARSE_REFINED" \
  --output_path "$SPARSE_PLY" \
  --output_type PLY \
  >"$LOGS/model_converter_refined_ply.log" 2>&1 || true

REFINED_TRANSFORMS_ARGS=(
  --cameras "$REFINED_TXT/cameras.txt"
  --images "$REFINED_TXT/images.txt"
  --output "$OUTPUT/transforms_refined.json"
)
if [[ -f "$SPARSE_PLY" ]]; then
  REFINED_TRANSFORMS_ARGS+=(--ply "$SPARSE_PLY")
fi
python3 "$HELPER" write-refined-transforms "${REFINED_TRANSFORMS_ARGS[@]}" \
  >"$REPORTS/transforms_refined_summary.json"

python3 "$HELPER" pose-delta \
  --original "$TRANSFORMS" \
  --refined "$OUTPUT/transforms_refined.json" \
  --output "$REPORTS/pose_delta_after_ba.json" \
  >"$LOGS/pose_delta_after_ba.log"

python3 "$HELPER" quality-report \
  --model-analyzer "$REPORTS/model_analyzer.txt" \
  --pose-delta "$REPORTS/pose_delta_after_ba.json" \
  --output "$REPORTS/colmap_quality_report.json" \
  >"$LOGS/colmap_quality_report.log"

cp "$ATTEMPTS/$SELECTED_ATTEMPT/colmap_quality_gate.json" "$REPORTS/colmap_quality_gate.json"
write_matching_summary "$SELECTED_ATTEMPT"

python3 "$PREPARE_NS" --colmap-dataset "$OUTPUT" --colmap-bin "$COLMAP_BIN" --force \
  >"$REPORTS/splatfacto_prepare_summary.json"
cp "$OUTPUT/transforms.json" "$OUTPUT/transforms_refined_for_splatfacto.json"

require_path "$SPARSE_REFINED/images.bin"
require_path "$OUTPUT/transforms_refined.json"

log "done"
log "COLMAP output: $OUTPUT"
log "refined Nerfstudio transforms: $OUTPUT/transforms_refined.json"
