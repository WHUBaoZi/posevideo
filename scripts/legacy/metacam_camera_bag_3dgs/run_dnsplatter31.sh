#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

usage() {
  cat >&2 <<USAGE
Usage: scripts/run_dnsplatter31.sh <dataset_dir>

Prepare and optionally train DN-Splatter variants from the MetaCam COLMAP output.

Default input:
  <dataset_dir>/outputs/3dgs/colmap_fastlio_init_multiview_fov90_2hz_3views_native
  <dataset_dir>/outputs/3dgs/colmap_fastlio_init_multiview_fov90_2hz_3views_native/lidar_init_for_3dgs.ply
  3dgs/dn_splatter

Default output:
  <dataset_dir>/outputs/3dgs/dnsplatter_fastlio_init_multiview_fov90_2hz_3views_native

Environment:
  COLMAP_DATASET          override COLMAP dataset directory
  ALIGNED_LIDAR_PLY       override aligned LiDAR PLY
  DNSPLATTER_ROOT         default: <repo>/3dgs/dn_splatter
  DNSPLATTER_OUTPUT       override output directory
  DNS_DEPTH_SOURCE        both, lidar, or mono; default: both
  DNS_ITERATIONS          default: 2000
  DNS_FULL_ITERATIONS     optional convenience override for DNS_ITERATIONS
  DNS_USE_NORMALS         default: 1
  DNS_TARGET_POINTS       default: 300000
  DNS_DEPTH_LAMBDA        default: 0.05
  DNS_NORMAL_LAMBDA       default: 0.1
  DNS_DEPTH_LOSS_TYPE     default: EdgeAwareLogL1
  DNS_NORMAL_FORMAT       default: omnidata
  DNS_CULL_ALPHA_THRESH   default: 0.1
  DNS_CULL_SCALE_THRESH   default: 0.5
  DNS_DENSIFY_GRAD_THRESH default: 0.0008
  DNS_STOP_SPLIT_AT       default: 15000
  DNS_EXPORT_PLY          export gaussian splat PLY after training; default: 1
  DNS_EXPORT_ONLY         set to 1 to export existing checkpoints without training
  GPU                     default: 0
  SKIP_TRAIN              set to 1 to prepare/validate datasets only
  FORCE                   set to 1 to rebuild prepared datasets and outputs
USAGE
}

log() {
  printf '[metacam-dnsplatter] %s\n' "$*"
}

die() {
  printf '[metacam-dnsplatter] ERROR: %s\n' "$*" >&2
  exit 1
}

resolve_path() {
  python3 -c 'import pathlib, sys; print(pathlib.Path(sys.argv[1]).expanduser().resolve())' "$1"
}

require_path() {
  local path="$1"
  [[ -e "$path" ]] || die "Missing required path: $path"
}

count_files() {
  local dir="$1"
  local glob="$2"
  if [[ ! -d "$dir" ]]; then
    printf '0'
    return
  fi
  find "$dir" -maxdepth 1 -type f -name "$glob" | wc -l
}

count_named_frame_files() {
  local dataset="$1"
  local subdir="$2"
  local suffix="$3"
  python3 - "$dataset" "$subdir" "$suffix" <<'PY'
import json
import sys
from pathlib import Path

dataset = Path(sys.argv[1])
subdir = sys.argv[2]
suffix = sys.argv[3]
meta = json.loads((dataset / "transforms.json").read_text(encoding="utf-8"))
count = 0
for frame in meta["frames"]:
    image = Path(frame["file_path"])
    stem = image.name[: -len(image.suffix)] if image.suffix else image.name
    if (dataset / subdir / f"{stem}{suffix}").is_file():
        count += 1
print(count)
PY
}

ensure_omnidata_weights() {
  if [[ "${DNS_NORMAL_FORMAT}" != "omnidata" || "${DNS_USE_NORMALS}" != "1" ]]; then
    return
  fi
  local ckpt="${DNSPLATTER_ROOT}/omnidata_ckpt/omnidata_dpt_normal_v2.ckpt"
  if [[ -f "${ckpt}" ]]; then
    return
  fi
  log "download Omnidata normal checkpoint: ${ckpt}"
  (
    cd "${DNSPLATTER_ROOT}"
    PYTHONNOUSERSITE=1 "${DNS_PYTHON}" dn_splatter/data/download_scripts/download_omnidata.py \
      --save-dir "${DNSPLATTER_ROOT}/omnidata_ckpt"
  )
  [[ -f "${ckpt}" ]] || die "Failed to download Omnidata checkpoint: ${ckpt}"
}

run_pretrained_depth() {
  local dataset="$1"
  local expected="$2"
  local have
  have="$(count_named_frame_files "${dataset}" "mono_depth" ".npy")"
  if [[ "${FORCE}" != "1" && "${have}" -ge "${expected}" ]]; then
    log "reuse mono depths: ${dataset}/mono_depth (${have})"
    return
  fi
  rm -rf "${dataset}/mono_depth"
  log "generate mono depths: ${dataset}"
  (
    cd "${DNSPLATTER_ROOT}"
    CUDA_VISIBLE_DEVICES="${GPU}" PYTHONNOUSERSITE=1 "${DNS_PYTHON}" -m dn_splatter.scripts.depth_from_pretrain \
      --data-dir "${dataset}" \
      --save-path "${dataset}/mono_depth"
  )
}

run_pretrained_normals() {
  local dataset="$1"
  local expected="$2"
  local have
  have="$(count_named_frame_files "${dataset}" "normals_from_pretrain" ".png")"
  if [[ "${FORCE}" != "1" && "${have}" -ge "${expected}" ]]; then
    log "reuse normals: ${dataset}/normals_from_pretrain (${have})"
    return
  fi
  rm -rf "${dataset}/normals_from_pretrain"
  log "generate mono normals: ${dataset}"
  (
    cd "${DNSPLATTER_ROOT}"
    CUDA_VISIBLE_DEVICES="${GPU}" PYTHONNOUSERSITE=1 "${DNS_PYTHON}" -m dn_splatter.scripts.normals_from_pretrain \
      --data-dir "${dataset}" \
      --save-path "${dataset}/normals_from_pretrain" \
      --normal-format "${DNS_NORMAL_FORMAT}"
  )
}

link_normals() {
  local src="$1"
  local dst="$2"
  local expected="$3"
  local have
  have="$(count_named_frame_files "${dst}" "normals_from_pretrain" ".png")"
  if [[ "${FORCE}" != "1" && "${have}" -ge "${expected}" ]]; then
    log "reuse linked normals: ${dst}/normals_from_pretrain (${have})"
    return
  fi
  if [[ "${FORCE}" == "1" ]]; then
    rm -rf "${dst}/normals_from_pretrain"
  fi
  rm -rf "${dst}/normals_from_pretrain"
  mkdir -p "${dst}/normals_from_pretrain"
  log "link normals: ${src}/normals_from_pretrain -> ${dst}/normals_from_pretrain"
  find "${src}/normals_from_pretrain" -maxdepth 1 -type f -name '*.png' -print0 |
    while IFS= read -r -d '' file; do
      ln -f "${file}" "${dst}/normals_from_pretrain/$(basename "${file}")" 2>/dev/null || cp -p "${file}" "${dst}/normals_from_pretrain/$(basename "${file}")"
    done
}

align_mono_depths() {
  local dataset="$1"
  local expected="$2"
  local have
  have="$(count_named_frame_files "${dataset}" "mono_depth" "_aligned.npy")"
  if [[ "${FORCE}" != "1" && "${have}" -ge "${expected}" ]]; then
    log "reuse aligned mono depths: ${dataset}/mono_depth (${have})"
    return
  fi
  log "align mono depths to LiDAR projection: ${dataset}"
  PYTHONNOUSERSITE=1 "${DNS_PYTHON}" -m dn_splatter.scripts.metacam_lidar_align_depth \
    --dataset "${dataset}" \
    --depth-dir "${dataset}/sfm_depths_lidar" \
    --output-dir "${dataset}/mono_depth" \
    --summary-path "${dataset}/reports/mono_lidar_alignment_summary.json"
}

validate_dataset() {
  local dataset="$1"
  local mode="$2"
  local expected
  expected="$(find "${dataset}/images" -type f | wc -l)"
  require_path "${dataset}/transforms.json"
  require_path "${dataset}/lidar_seed.ply"
  [[ "${expected}" -gt 0 ]] || die "No images found in ${dataset}/images"
  if [[ "${DNS_USE_NORMALS}" == "1" ]]; then
    local normals
    normals="$(count_named_frame_files "${dataset}" "normals_from_pretrain" ".png")"
    [[ "${normals}" -ge "${expected}" ]] || die "Expected ${expected} normals for ${mode}, found ${normals}"
  fi
  if [[ "${mode}" == "lidar" ]]; then
    local depths
    depths="$(count_files "${dataset}/sfm_depths_lidar" '*.npy')"
    [[ "${depths}" -ge "${expected}" ]] || die "Expected ${expected} LiDAR depth maps, found ${depths}"
  else
    local aligned
    aligned="$(count_named_frame_files "${dataset}" "mono_depth" "_aligned.npy")"
    [[ "${aligned}" -ge "${expected}" ]] || die "Expected ${expected} aligned mono depth maps, found ${aligned}"
  fi
}

train_variant() {
  local variant="$1"
  local dataset="$2"
  local depth_mode="$3"
  local output_dir="${DNSPLATTER_OUTPUT}/${variant}"
  if [[ "${FORCE}" == "1" ]]; then
    rm -rf "${output_dir}"
  fi
  mkdir -p "${output_dir}"
  log "train ${variant}: ${DNS_ITERATIONS} iterations"
  local normal_args=(--pipeline.model.use-normal-loss False --pipeline.model.use-normal-tv-loss False)
  local parser_normal_args=(--load-normals False)
  if [[ "${DNS_USE_NORMALS}" == "1" ]]; then
    normal_args=(--pipeline.model.use-normal-loss True --pipeline.model.use-normal-tv-loss True --pipeline.model.normal-supervision mono --pipeline.model.normal-lambda "${DNS_NORMAL_LAMBDA}")
    parser_normal_args=(--load-normals True --normal-format "${DNS_NORMAL_FORMAT}")
  fi
  CUDA_VISIBLE_DEVICES="${GPU}" PYTHONNOUSERSITE=1 "${NS_TRAIN}" dn-splatter \
    --output-dir "${output_dir}" \
    --experiment-name "${variant}" \
    --max-num-iterations "${DNS_ITERATIONS}" \
    --viewer.quit-on-train-completion True \
    --vis tensorboard \
    --pipeline.model.use-depth-loss True \
    --pipeline.model.depth-loss-type "${DNS_DEPTH_LOSS_TYPE}" \
    --pipeline.model.depth-lambda "${DNS_DEPTH_LAMBDA}" \
    --pipeline.model.cull-alpha-thresh "${DNS_CULL_ALPHA_THRESH}" \
    --pipeline.model.cull-scale-thresh "${DNS_CULL_SCALE_THRESH}" \
    --pipeline.model.densify-grad-thresh "${DNS_DENSIFY_GRAD_THRESH}" \
    --pipeline.model.stop-split-at "${DNS_STOP_SPLIT_AT}" \
    "${normal_args[@]}" \
    normal-nerfstudio \
    --data "${dataset}" \
    --depth-unit-scale-factor 1.0 \
    --depth-mode "${depth_mode}" \
    --orientation-method none \
    --center-method poses \
    "${parser_normal_args[@]}"
}

latest_config_for_variant() {
  local variant="$1"
  find "${DNSPLATTER_OUTPUT}/${variant}" -type f -name config.yml 2>/dev/null | sort | tail -n 1
}

export_variant_ply() {
  local variant="$1"
  local config_path
  config_path="$(latest_config_for_variant "${variant}")"
  [[ -n "${config_path}" ]] || die "No trained config.yml found for ${variant}; cannot export PLY"
  require_path "${config_path}"

  local export_dir="${DNSPLATTER_OUTPUT}/exports/${variant}"
  rm -rf "${export_dir}"
  mkdir -p "${export_dir}"
  log "export ${variant} gaussian PLY"
  CUDA_VISIBLE_DEVICES="${GPU}" PYTHONNOUSERSITE=1 "${NS_EXPORT}" gaussian-splat \
    --load-config "${config_path}" \
    --output-dir "${export_dir}"

  require_path "${export_dir}/splat.ply"
  ln -f "${export_dir}/splat.ply" "${DNSPLATTER_OUTPUT}/exports/${variant}_splat.ply" 2>/dev/null || \
    cp -p "${export_dir}/splat.ply" "${DNSPLATTER_OUTPUT}/exports/${variant}_splat.ply"
  log "exported ${variant}: ${DNSPLATTER_OUTPUT}/exports/${variant}_splat.ply"
}

export_requested_variants() {
  if [[ "${DNS_EXPORT_PLY}" != "1" ]]; then
    log "DNS_EXPORT_PLY=0, skip PLY export"
    return
  fi
  mkdir -p "${DNSPLATTER_OUTPUT}/exports"
  if [[ "${DNS_DEPTH_SOURCE}" == "both" || "${DNS_DEPTH_SOURCE}" == "lidar" ]]; then
    export_variant_ply lidar_depth
  fi
  if [[ "${DNS_DEPTH_SOURCE}" == "both" || "${DNS_DEPTH_SOURCE}" == "mono" ]]; then
    export_variant_ply mono_depth
  fi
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
COLMAP_DATASET="${COLMAP_DATASET:-${THREEDGS_DIR}/colmap_fastlio_init_multiview_fov90_2hz_3views_native}"
ALIGNED_LIDAR_PLY="${ALIGNED_LIDAR_PLY:-${COLMAP_DATASET}/lidar_init_for_3dgs.ply}"
DNSPLATTER_ROOT="${DNSPLATTER_ROOT:-${REPO_ROOT}/3dgs/dn_splatter}"
DNSPLATTER_OUTPUT="${DNSPLATTER_OUTPUT:-${THREEDGS_DIR}/dnsplatter_fastlio_init_multiview_fov90_2hz_3views_native}"
DNS_DEPTH_SOURCE="${DNS_DEPTH_SOURCE:-both}"
DNS_ITERATIONS="${DNS_FULL_ITERATIONS:-${DNS_ITERATIONS:-2000}}"
DNS_USE_NORMALS="${DNS_USE_NORMALS:-1}"
DNS_TARGET_POINTS="${DNS_TARGET_POINTS:-300000}"
DNS_DEPTH_LAMBDA="${DNS_DEPTH_LAMBDA:-0.05}"
DNS_NORMAL_LAMBDA="${DNS_NORMAL_LAMBDA:-0.1}"
DNS_DEPTH_LOSS_TYPE="${DNS_DEPTH_LOSS_TYPE:-EdgeAwareLogL1}"
DNS_NORMAL_FORMAT="${DNS_NORMAL_FORMAT:-omnidata}"
DNS_CULL_ALPHA_THRESH="${DNS_CULL_ALPHA_THRESH:-0.1}"
DNS_CULL_SCALE_THRESH="${DNS_CULL_SCALE_THRESH:-0.5}"
DNS_DENSIFY_GRAD_THRESH="${DNS_DENSIFY_GRAD_THRESH:-0.0008}"
DNS_STOP_SPLIT_AT="${DNS_STOP_SPLIT_AT:-15000}"
DNS_EXPORT_PLY="${DNS_EXPORT_PLY:-1}"
DNS_EXPORT_ONLY="${DNS_EXPORT_ONLY:-0}"
GPU="${GPU:-0}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"
FORCE="${FORCE:-0}"

case "${DNS_DEPTH_SOURCE}" in
  both|lidar|mono) ;;
  *) die "DNS_DEPTH_SOURCE must be one of: both, lidar, mono" ;;
esac

DNS_PYTHON="${DNS_PYTHON:-${DNSPLATTER_ROOT}/.pixi/envs/default/bin/python}"
NS_TRAIN="${NS_TRAIN:-${DNSPLATTER_ROOT}/.pixi/envs/default/bin/ns-train}"
NS_EXPORT="${NS_EXPORT:-${DNSPLATTER_ROOT}/.pixi/envs/default/bin/ns-export}"
PREPARE_SCRIPT="${REPO_ROOT}/scripts/metacam/prepare_dnsplatter_dual_depth_dataset.py"

require_path "${COLMAP_DATASET}/images"
require_path "${COLMAP_DATASET}/sparse/0"
require_path "${ALIGNED_LIDAR_PLY}"
require_path "${DNS_PYTHON}"
require_path "${NS_TRAIN}"
if [[ "${DNS_EXPORT_PLY}" == "1" || "${DNS_EXPORT_ONLY}" == "1" ]]; then
  require_path "${NS_EXPORT}"
fi
require_path "${PREPARE_SCRIPT}"

log "dataset: ${DATASET_DIR}"
log "COLMAP dataset: ${COLMAP_DATASET}"
log "aligned LiDAR: ${ALIGNED_LIDAR_PLY}"
log "output: ${DNSPLATTER_OUTPUT}"
log "depth_source=${DNS_DEPTH_SOURCE}, iterations=${DNS_ITERATIONS}, normals=${DNS_USE_NORMALS}, export_ply=${DNS_EXPORT_PLY}, gpu=${GPU}"
log "loss: depth_lambda=${DNS_DEPTH_LAMBDA}, normal_lambda=${DNS_NORMAL_LAMBDA}; densify/cull: cull_alpha=${DNS_CULL_ALPHA_THRESH}, cull_scale=${DNS_CULL_SCALE_THRESH}, densify_grad=${DNS_DENSIFY_GRAD_THRESH}, stop_split_at=${DNS_STOP_SPLIT_AT}"

if [[ "${DNS_EXPORT_ONLY}" == "1" ]]; then
  export_requested_variants
  log "DN-Splatter output: ${DNSPLATTER_OUTPUT}"
  exit 0
fi

PREPARE_ARGS=(
  --colmap-dataset "${COLMAP_DATASET}"
  --aligned-lidar-ply "${ALIGNED_LIDAR_PLY}"
  --output "${DNSPLATTER_OUTPUT}"
  --depth-source "${DNS_DEPTH_SOURCE}"
  --target-points "${DNS_TARGET_POINTS}"
)
if [[ "${FORCE}" == "1" ]]; then
  PREPARE_ARGS+=(--force)
fi
python3 "${PREPARE_SCRIPT}" "${PREPARE_ARGS[@]}"

LIDAR_DATASET="${DNSPLATTER_OUTPUT}/datasets/lidar_depth"
MONO_DATASET="${DNSPLATTER_OUTPUT}/datasets/mono_depth"
IMAGE_COUNT="$(find "${LIDAR_DATASET}/images" -type f | wc -l)"
[[ "${IMAGE_COUNT}" -gt 0 ]] || die "No prepared images found"

if [[ "${DNS_USE_NORMALS}" == "1" ]]; then
  ensure_omnidata_weights
  run_pretrained_normals "${LIDAR_DATASET}" "${IMAGE_COUNT}"
  if [[ "${DNS_DEPTH_SOURCE}" == "both" || "${DNS_DEPTH_SOURCE}" == "mono" ]]; then
    link_normals "${LIDAR_DATASET}" "${MONO_DATASET}" "${IMAGE_COUNT}"
  fi
fi

if [[ "${DNS_DEPTH_SOURCE}" == "both" || "${DNS_DEPTH_SOURCE}" == "mono" ]]; then
  run_pretrained_depth "${MONO_DATASET}" "${IMAGE_COUNT}"
  align_mono_depths "${MONO_DATASET}" "${IMAGE_COUNT}"
fi

if [[ "${DNS_DEPTH_SOURCE}" == "both" || "${DNS_DEPTH_SOURCE}" == "lidar" ]]; then
  validate_dataset "${LIDAR_DATASET}" lidar
fi
if [[ "${DNS_DEPTH_SOURCE}" == "both" || "${DNS_DEPTH_SOURCE}" == "mono" ]]; then
  validate_dataset "${MONO_DATASET}" mono
fi

if [[ "${SKIP_TRAIN}" == "1" ]]; then
  log "SKIP_TRAIN=1, prepared datasets only"
  log "output: ${DNSPLATTER_OUTPUT}"
  exit 0
fi

if [[ "${DNS_DEPTH_SOURCE}" == "both" || "${DNS_DEPTH_SOURCE}" == "lidar" ]]; then
  train_variant lidar_depth "${LIDAR_DATASET}" sensor
fi
if [[ "${DNS_DEPTH_SOURCE}" == "both" || "${DNS_DEPTH_SOURCE}" == "mono" ]]; then
  train_variant mono_depth "${MONO_DATASET}" mono
fi

export_requested_variants

log "done"
log "DN-Splatter output: ${DNSPLATTER_OUTPUT}"
