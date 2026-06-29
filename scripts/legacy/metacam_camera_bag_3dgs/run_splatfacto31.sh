#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

usage() {
  cat >&2 <<USAGE
Usage: scripts/run_splatfacto31.sh <dataset_dir>

Run Nerfstudio Splatfacto/gsplat from an existing MetaCam COLMAP dataset.

Expected default input:
  <dataset_dir>/outputs/3dgs/colmap_fastlio_init_multiview_fov90_2hz_3views_1280

Outputs:
  <dataset_dir>/outputs/3dgs/splatfacto_fastlio_init_multiview_fov90_2hz_3views_1280

Environment:
  COLMAP_DATASET             override COLMAP dataset directory
  SPLATFACTO_OUTPUT          override output directory
  SPLATFACTO_METHOD          splatfacto or splatfacto-big; default: splatfacto
  SPLATFACTO_ITERATIONS      default: 30000
  SPLATFACTO_EXTRA_ARGS      extra args appended to ns-train
  NERFSTUDIO_ROOT            default: <repo>/third_party/nerfstudio
  NERFSTUDIO_VENV            default: <NERFSTUDIO_ROOT>/.venv
  NERFSTUDIO_INSTALL_SPEC    default: nerfstudio gsplat
  NERFSTUDIO_TORCH_SPEC      default: torch==2.3.1 torchvision==0.18.1
  NERFSTUDIO_TORCH_WHEELHOUSE default: <repo>/third_party/FastGS/.wheelhouse_cp310
  COLMAP_BIN                 default: colmap
  GPU                        default: 0
  SKIP_TRAIN                 set to 1 to install/validate only
  EXPORT_ONLY                set to 1 to export existing latest config only
  FORCE                      set to 1 to rebuild output directory
USAGE
}

log() {
  printf '[metacam-splatfacto] %s\n' "$*"
}

die() {
  printf '[metacam-splatfacto] ERROR: %s\n' "$*" >&2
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
[[ -d "$DATASET_DIR" ]] || die "Dataset directory does not exist: $DATASET_DIR"

THREEDGS_DIR="${THREEDGS_DIR:-${DATASET_DIR}/outputs/3dgs}"
COLMAP_DATASET="${COLMAP_DATASET:-${THREEDGS_DIR}/colmap_fastlio_init_multiview_fov90_2hz_3views_1280}"
SPLATFACTO_OUTPUT="${SPLATFACTO_OUTPUT:-${THREEDGS_DIR}/splatfacto_fastlio_init_multiview_fov90_2hz_3views_1280}"
SPLATFACTO_METHOD="${SPLATFACTO_METHOD:-splatfacto}"
SPLATFACTO_ITERATIONS="${SPLATFACTO_ITERATIONS:-30000}"
SPLATFACTO_EXTRA_ARGS="${SPLATFACTO_EXTRA_ARGS:-}"
NERFSTUDIO_ROOT="${NERFSTUDIO_ROOT:-${REPO_ROOT}/third_party/nerfstudio}"
NERFSTUDIO_VENV="${NERFSTUDIO_VENV:-${NERFSTUDIO_ROOT}/.venv}"
NERFSTUDIO_INSTALL_SPEC="${NERFSTUDIO_INSTALL_SPEC:-nerfstudio gsplat}"
NERFSTUDIO_TORCH_SPEC="${NERFSTUDIO_TORCH_SPEC:-torch==2.3.1 torchvision==0.18.1}"
NERFSTUDIO_TORCH_WHEELHOUSE="${NERFSTUDIO_TORCH_WHEELHOUSE:-${REPO_ROOT}/third_party/FastGS/.wheelhouse_cp310}"
COLMAP_BIN="${COLMAP_BIN:-colmap}"
GPU="${GPU:-0}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"
EXPORT_ONLY="${EXPORT_ONLY:-0}"
FORCE="${FORCE:-0}"

case "$SPLATFACTO_METHOD" in
  splatfacto|splatfacto-big)
    ;;
  *)
    die "Invalid SPLATFACTO_METHOD=$SPLATFACTO_METHOD; expected splatfacto or splatfacto-big"
    ;;
esac

require_path "$COLMAP_DATASET/images"
require_path "$COLMAP_DATASET/sparse/0"
command -v "$COLMAP_BIN" >/dev/null 2>&1 || die "COLMAP_BIN not found: $COLMAP_BIN"

PYTHON_BIN="${NERFSTUDIO_VENV}/bin/python"
PIP_BIN="${NERFSTUDIO_VENV}/bin/pip"
NS_TRAIN="${NERFSTUDIO_VENV}/bin/ns-train"
NS_EXPORT="${NERFSTUDIO_VENV}/bin/ns-export"
RUN_DIR="${SPLATFACTO_OUTPUT}/runs/${SPLATFACTO_METHOD}"
EXPORT_DIR="${SPLATFACTO_OUTPUT}/exports"
REPORT_DIR="${SPLATFACTO_OUTPUT}/reports"
FIXED_EXPORT_PLY="${EXPORT_DIR}/splatfacto_splat.ply"
PREPARE_SCRIPT="${REPO_ROOT}/scripts/metacam/prepare_splatfacto_dataset.py"

log "dataset: $DATASET_DIR"
log "COLMAP dataset: $COLMAP_DATASET"
log "output: $SPLATFACTO_OUTPUT"
log "method=$SPLATFACTO_METHOD, iterations=$SPLATFACTO_ITERATIONS, gpu=$GPU"
log "nerfstudio venv: $NERFSTUDIO_VENV"

mkdir -p "$NERFSTUDIO_ROOT"
if [[ ! -x "$PYTHON_BIN" || ! -x "$PIP_BIN" ]]; then
  log "Creating Nerfstudio venv"
  rm -rf "$NERFSTUDIO_VENV"
  python3 -m venv "$NERFSTUDIO_VENV"
fi

log "Installing/verifying Nerfstudio dependencies"
"$PIP_BIN" install --upgrade pip setuptools wheel ninja
if [[ -n "$NERFSTUDIO_TORCH_SPEC" ]]; then
  log "Installing/verifying torch stack: $NERFSTUDIO_TORCH_SPEC"
  TORCH_WHEEL=""
  TORCHVISION_WHEEL=""
  if [[ "$NERFSTUDIO_TORCH_SPEC" == "torch==2.3.1 torchvision==0.18.1" && -d "$NERFSTUDIO_TORCH_WHEELHOUSE" ]]; then
    TORCH_WHEEL="$(find "$NERFSTUDIO_TORCH_WHEELHOUSE" -maxdepth 1 -name 'torch-2.3.1-*.whl' -print -quit)"
    TORCHVISION_WHEEL="$(find "$NERFSTUDIO_TORCH_WHEELHOUSE" -maxdepth 1 -name 'torchvision-0.18.1-*.whl' -print -quit)"
  fi
  if [[ -n "$TORCH_WHEEL" && -n "$TORCHVISION_WHEEL" ]]; then
    mapfile -t LOCAL_TORCH_WHEELS < <(
      find "$NERFSTUDIO_TORCH_WHEELHOUSE" -maxdepth 1 -type f \( \
        -name 'nvidia_*.whl' -o \
        -name 'triton-*.whl' -o \
        -name 'torch-2.3.1-*.whl' -o \
        -name 'torchvision-0.18.1-*.whl' \
      \) | sort
    )
    "$PIP_BIN" install --no-deps "${LOCAL_TORCH_WHEELS[@]}"
  elif [[ -d "$NERFSTUDIO_TORCH_WHEELHOUSE" ]]; then
    # shellcheck disable=SC2086
    "$PIP_BIN" install --find-links "$NERFSTUDIO_TORCH_WHEELHOUSE" $NERFSTUDIO_TORCH_SPEC
  else
    # shellcheck disable=SC2086
    "$PIP_BIN" install $NERFSTUDIO_TORCH_SPEC
  fi
fi
# shellcheck disable=SC2086
"$PIP_BIN" install $NERFSTUDIO_INSTALL_SPEC

require_path "$NS_TRAIN"
require_path "$NS_EXPORT"

"$NS_TRAIN" --help >/dev/null
"$NS_EXPORT" --help >/dev/null
require_path "$PREPARE_SCRIPT"

log "Preparing Nerfstudio transforms.json from COLMAP"
PREPARE_ARGS=(
  --colmap-dataset "$COLMAP_DATASET"
  --colmap-bin "$COLMAP_BIN"
)
if [[ "$FORCE" == "1" ]]; then
  PREPARE_ARGS+=(--force)
fi
"$PYTHON_BIN" "$PREPARE_SCRIPT" "${PREPARE_ARGS[@]}"
require_path "$COLMAP_DATASET/transforms.json"

if [[ "$SKIP_TRAIN" == "1" ]]; then
  log "SKIP_TRAIN=1, environment and COLMAP dataset validated"
  exit 0
fi

if [[ "$FORCE" == "1" && "$EXPORT_ONLY" != "1" ]]; then
  rm -rf "$SPLATFACTO_OUTPUT"
fi
mkdir -p "$RUN_DIR" "$EXPORT_DIR" "$REPORT_DIR"

find_latest_config() {
  find "$RUN_DIR" -type f -name config.yml -printf '%T@ %p\n' 2>/dev/null | sort -nr | awk 'NR==1 {sub(/^[^ ]+ /, ""); print}'
}

if [[ "$EXPORT_ONLY" != "1" ]]; then
  log "Starting Splatfacto training"
  start_time="$(date +%s)"
  (
    cd "$REPO_ROOT"
    # shellcheck disable=SC2206
    EXTRA_ARGS=($SPLATFACTO_EXTRA_ARGS)
    CUDA_VISIBLE_DEVICES="$GPU" "$NS_TRAIN" "$SPLATFACTO_METHOD" \
      --data "$COLMAP_DATASET" \
      --output-dir "$RUN_DIR" \
      --max-num-iterations "$SPLATFACTO_ITERATIONS" \
      --viewer.quit-on-train-completion True \
      "${EXTRA_ARGS[@]}"
  )
  end_time="$(date +%s)"
  echo "$((end_time - start_time))" > "${REPORT_DIR}/train_seconds.txt"
fi

CONFIG_PATH="$(find_latest_config)"
if [[ -z "$CONFIG_PATH" ]]; then
  die "Could not find Nerfstudio config.yml under $RUN_DIR"
fi

log "Exporting Gaussian splat from config: $CONFIG_PATH"
rm -rf "${EXPORT_DIR}/splat"
CUDA_VISIBLE_DEVICES="$GPU" "$NS_EXPORT" gaussian-splat \
  --load-config "$CONFIG_PATH" \
  --output-dir "${EXPORT_DIR}/splat"

EXPORTED_PLY="$(find "${EXPORT_DIR}/splat" -type f -name '*.ply' -print -quit)"
if [[ -z "$EXPORTED_PLY" ]]; then
  die "Could not find exported .ply under ${EXPORT_DIR}/splat"
fi
cp -f "$EXPORTED_PLY" "$FIXED_EXPORT_PLY"

"$PYTHON_BIN" - <<PY
from pathlib import Path
import json

def ply_vertices(path: Path) -> int:
    with path.open("rb") as f:
        for raw in f:
            line = raw.decode("ascii", errors="ignore").strip()
            if line.startswith("element vertex "):
                return int(line.split()[-1])
            if line == "end_header":
                break
    return -1

ply = Path("$FIXED_EXPORT_PLY")
seconds_path = Path("$REPORT_DIR") / "train_seconds.txt"
report = {
    "method": "$SPLATFACTO_METHOD",
    "iterations": int("$SPLATFACTO_ITERATIONS"),
    "dataset": "$COLMAP_DATASET",
    "output": "$SPLATFACTO_OUTPUT",
    "config": "$CONFIG_PATH",
    "export_ply": str(ply),
    "ply_size_bytes": ply.stat().st_size,
    "gaussian_vertices": ply_vertices(ply),
    "train_seconds": int(seconds_path.read_text()) if seconds_path.exists() else None,
}
out = Path("$REPORT_DIR") / "splatfacto_summary.json"
out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
print(json.dumps(report, indent=2, ensure_ascii=False))
PY

log "done"
log "Splatfacto output: $SPLATFACTO_OUTPUT"
log "PLY export: $FIXED_EXPORT_PLY"
