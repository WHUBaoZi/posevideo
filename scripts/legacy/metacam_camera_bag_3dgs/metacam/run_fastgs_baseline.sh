#!/usr/bin/env bash
set -euo pipefail

usage() {
  cat <<'EOF'
Run FastGS COLMAP-sparse and LiDAR-init baselines.

Usage:
  scripts/metacam/run_fastgs_baseline.sh \
    --colmap-dataset /abs/path/colmap_dataset \
    --aligned-lidar-ply /abs/path/lidar_init_for_3dgs.ply \
    --output /abs/path/fastgs_baseline \
    --fastgs-root /abs/path/third_party/FastGS

Required arguments:
  --colmap-dataset       Refined COLMAP dataset root containing images/ and sparse/0/
  --aligned-lidar-ply    LiDAR PLY already aligned to refined COLMAP coordinates
  --output               Output directory
  --fastgs-root          FastGS repo root

Optional arguments:
  --iterations N         Training iterations, default 30000
  --resolution VALUE     FastGS resolution argument, default 1
  --target-points N      LiDAR init target point count, default 500000
  --crop-margin-m VALUE  LiDAR crop margin beyond trajectory radius, default 80
  --gpu ID               CUDA_VISIBLE_DEVICES value, default 0
  --only NAME            Run only one branch: all, colmap_sparse, or lidar_init. Default all
  --force                Rebuild LiDAR-init dataset and overwrite FastGS outputs
  --skip-train           Build/validate datasets only

Environment:
  FASTGS_VENV            venv path, default <fastgs-root>/.venv
  COLMAP_BIN             colmap executable, default colmap
  FASTGS_EXTRA_ARGS      extra arguments appended to each train.py call
EOF
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
METACAM_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
BUILD_SCRIPT="$METACAM_ROOT/scripts/metacam/build_lidar_init_3dgs_dataset.py"

COLMAP_DATASET=""
ALIGNED_LIDAR_PLY=""
OUTPUT_DIR=""
FASTGS_ROOT=""
ITERATIONS="30000"
RESOLUTION="1"
TARGET_POINTS="500000"
CROP_MARGIN_M="80"
GPU_ID="0"
ONLY="all"
FORCE=0
SKIP_TRAIN=0
COLMAP_BIN="${COLMAP_BIN:-colmap}"
FASTGS_EXTRA_ARGS="${FASTGS_EXTRA_ARGS:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --colmap-dataset)
      COLMAP_DATASET="$2"
      shift 2
      ;;
    --aligned-lidar-ply)
      ALIGNED_LIDAR_PLY="$2"
      shift 2
      ;;
    --output)
      OUTPUT_DIR="$2"
      shift 2
      ;;
    --fastgs-root)
      FASTGS_ROOT="$2"
      shift 2
      ;;
    --iterations)
      ITERATIONS="$2"
      shift 2
      ;;
    --resolution)
      RESOLUTION="$2"
      shift 2
      ;;
    --target-points)
      TARGET_POINTS="$2"
      shift 2
      ;;
    --crop-margin-m)
      CROP_MARGIN_M="$2"
      shift 2
      ;;
    --gpu)
      GPU_ID="$2"
      shift 2
      ;;
    --only)
      ONLY="$2"
      shift 2
      ;;
    --force)
      FORCE=1
      shift
      ;;
    --skip-train)
      SKIP_TRAIN=1
      shift
      ;;
    *)
      echo "Unknown argument: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

if [[ -z "$COLMAP_DATASET" || -z "$ALIGNED_LIDAR_PLY" || -z "$OUTPUT_DIR" || -z "$FASTGS_ROOT" ]]; then
  echo "Missing required arguments." >&2
  usage >&2
  exit 1
fi

case "$ONLY" in
  all|colmap_sparse|lidar_init)
    ;;
  *)
    echo "Invalid --only value: $ONLY" >&2
    echo "Expected one of: all, colmap_sparse, lidar_init" >&2
    exit 1
    ;;
esac

for path in "$BUILD_SCRIPT" "$COLMAP_DATASET/images" "$COLMAP_DATASET/sparse/0" "$ALIGNED_LIDAR_PLY" "$FASTGS_ROOT/train.py"; do
  if [[ ! -e "$path" ]]; then
    echo "Missing required path: $path" >&2
    exit 1
  fi
done

FASTGS_VENV="${FASTGS_VENV:-$FASTGS_ROOT/.venv}"
FASTGS_WHEELHOUSE="${FASTGS_WHEELHOUSE:-$FASTGS_ROOT/.wheelhouse_cp310}"
PYTHON_BIN="$FASTGS_VENV/bin/python"
PIP_BIN="$FASTGS_VENV/bin/pip"

COLMAP_SPARSE_DATASET="$COLMAP_DATASET"
LIDAR_DATASET="$OUTPUT_DIR/datasets/lidar_init"
COLMAP_MODEL_DIR="$OUTPUT_DIR/runs/fastgs_colmap_sparse"
LIDAR_MODEL_DIR="$OUTPUT_DIR/runs/fastgs_lidar_init"
EXPORT_DIR="$OUTPUT_DIR/exports"
REPORT_DIR="$OUTPUT_DIR/reports"

cat <<EOF
MetaCam FastGS baseline configuration:
  COLMAP_DATASET:    $COLMAP_DATASET
  ALIGNED_LIDAR_PLY: $ALIGNED_LIDAR_PLY
  OUTPUT_DIR:        $OUTPUT_DIR
  FASTGS_ROOT:       $FASTGS_ROOT
  FASTGS_VENV:       $FASTGS_VENV
  ITERATIONS:        $ITERATIONS
  RESOLUTION:        $RESOLUTION
  TARGET_POINTS:     $TARGET_POINTS
  GPU_ID:            $GPU_ID
  ONLY:              $ONLY
EOF

if [[ ! -x "$PYTHON_BIN" || ! -x "$PIP_BIN" ]]; then
  echo "Creating FastGS venv..."
  rm -rf "$FASTGS_VENV"
  python3 -m venv "$FASTGS_VENV"
fi

echo "Installing/verifying FastGS Python dependencies..."
"$PIP_BIN" install --upgrade pip setuptools wheel ninja
if [[ -d "$FASTGS_WHEELHOUSE" ]]; then
  "$PIP_BIN" install --find-links "$FASTGS_WHEELHOUSE" torch==2.3.1 torchvision==0.18.1
else
  "$PIP_BIN" install torch==2.3.1 torchvision==0.18.1
fi
"$PIP_BIN" install numpy==1.26.4 plyfile tqdm Pillow websockets

if [[ -f "$FASTGS_ROOT/submodules/fused-ssim/setup.py" ]]; then
  TORCH_CUDA_ARCH_LIST="8.9" "$PIP_BIN" install --no-build-isolation "$FASTGS_ROOT/submodules/fused-ssim"
fi
if [[ -f "$FASTGS_ROOT/submodules/simple-knn/setup.py" ]]; then
  TORCH_CUDA_ARCH_LIST="8.9" "$PIP_BIN" install --no-build-isolation "$FASTGS_ROOT/submodules/simple-knn"
fi
if [[ -f "$FASTGS_ROOT/submodules/diff-gaussian-rasterization_fastgs/setup.py" ]]; then
  TORCH_CUDA_ARCH_LIST="8.9" "$PIP_BIN" install --no-build-isolation "$FASTGS_ROOT/submodules/diff-gaussian-rasterization_fastgs"
fi

"$PYTHON_BIN" - <<'PY'
import torch
print("torch", torch.__version__)
print("cuda", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("FastGS requires CUDA, but torch.cuda.is_available() is False")
PY

BUILD_ARGS=(
  --colmap-dataset "$COLMAP_DATASET"
  --aligned-lidar-ply "$ALIGNED_LIDAR_PLY"
  --output "$LIDAR_DATASET"
  --target-points "$TARGET_POINTS"
  --crop-margin-m "$CROP_MARGIN_M"
  --colmap-bin "$COLMAP_BIN"
)
if [[ "$FORCE" == "1" ]]; then
  BUILD_ARGS+=(--force)
fi

if [[ -d "$LIDAR_DATASET/images" && -d "$LIDAR_DATASET/sparse/0" && "$FORCE" != "1" ]]; then
  echo "Reusing existing LiDAR-init standard 3DGS dataset: $LIDAR_DATASET"
elif [[ -e "$LIDAR_DATASET" && "$FORCE" != "1" ]]; then
  echo "Existing LiDAR-init dataset looks incomplete: $LIDAR_DATASET" >&2
  echo "Use FORCE=1 or --force to rebuild it." >&2
  exit 1
else
  echo "Building LiDAR-init standard 3DGS dataset..."
  "$PYTHON_BIN" "$BUILD_SCRIPT" "${BUILD_ARGS[@]}"
fi

echo "Validating datasets..."
"$COLMAP_BIN" model_analyzer --path "$COLMAP_SPARSE_DATASET/sparse/0"
"$COLMAP_BIN" model_analyzer --path "$LIDAR_DATASET/sparse/0"

if [[ "$SKIP_TRAIN" == "1" ]]; then
  echo "Datasets ready; skipping FastGS training because --skip-train was set."
  exit 0
fi

mkdir -p "$COLMAP_MODEL_DIR" "$LIDAR_MODEL_DIR" "$EXPORT_DIR" "$REPORT_DIR"
if [[ "$FORCE" == "1" ]]; then
  case "$ONLY" in
    all)
      rm -rf "$COLMAP_MODEL_DIR" "$LIDAR_MODEL_DIR"
      ;;
    colmap_sparse)
      rm -rf "$COLMAP_MODEL_DIR"
      ;;
    lidar_init)
      rm -rf "$LIDAR_MODEL_DIR"
      ;;
  esac
  mkdir -p "$COLMAP_MODEL_DIR" "$LIDAR_MODEL_DIR"
fi

run_fastgs() {
  local name="$1"
  local source_path="$2"
  local model_path="$3"
  local start_time
  local end_time
  start_time="$(date +%s)"
  echo "Starting FastGS run: $name"
  (
    cd "$FASTGS_ROOT"
    # shellcheck disable=SC2206
    EXTRA_ARGS=($FASTGS_EXTRA_ARGS)
    CUDA_VISIBLE_DEVICES="$GPU_ID" "$PYTHON_BIN" train.py \
      -s "$source_path" \
      -m "$model_path" \
      -r "$RESOLUTION" \
      --data_device cpu \
      --iterations "$ITERATIONS" \
      --save_iterations 7000 15000 "$ITERATIONS" \
      "${EXTRA_ARGS[@]}"
  )
  end_time="$(date +%s)"
  echo "$((end_time - start_time))" > "$model_path/train_seconds.txt"
}

if [[ "$ONLY" == "all" || "$ONLY" == "colmap_sparse" ]]; then
  run_fastgs "colmap_sparse" "$COLMAP_SPARSE_DATASET" "$COLMAP_MODEL_DIR"
fi
if [[ "$ONLY" == "all" || "$ONLY" == "lidar_init" ]]; then
  run_fastgs "lidar_init" "$LIDAR_DATASET" "$LIDAR_MODEL_DIR"
fi

find_final_ply() {
  local model_path="$1"
  find "$model_path" -path "*/point_cloud/iteration_${ITERATIONS}/point_cloud.ply" -print -quit
}

COLMAP_PLY="$(find_final_ply "$COLMAP_MODEL_DIR")"
LIDAR_PLY="$(find_final_ply "$LIDAR_MODEL_DIR")"
if [[ "$ONLY" == "all" || "$ONLY" == "colmap_sparse" ]]; then
  if [[ -z "$COLMAP_PLY" ]]; then
    echo "Could not find final COLMAP-sparse FastGS PLY." >&2
    exit 1
  fi
  cp -f "$COLMAP_PLY" "$EXPORT_DIR/colmap_sparse_splat.ply"
elif [[ -f "$EXPORT_DIR/colmap_sparse_splat.ply" ]]; then
  COLMAP_PLY="$EXPORT_DIR/colmap_sparse_splat.ply"
fi
if [[ "$ONLY" == "all" || "$ONLY" == "lidar_init" ]]; then
  if [[ -z "$LIDAR_PLY" ]]; then
    echo "Could not find final LiDAR-init FastGS PLY." >&2
    exit 1
  fi
  cp -f "$LIDAR_PLY" "$EXPORT_DIR/lidar_init_splat.ply"
elif [[ -f "$EXPORT_DIR/lidar_init_splat.ply" ]]; then
  LIDAR_PLY="$EXPORT_DIR/lidar_init_splat.ply"
fi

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

def report_one(name: str, dataset: str, model_dir: str, ply_path: str):
    ply = Path(ply_path)
    seconds_path = Path(model_dir) / "train_seconds.txt"
    return {
        "name": name,
        "dataset": dataset,
        "model_dir": model_dir,
        "export_ply": str(ply),
        "ply_size_bytes": ply.stat().st_size,
        "gaussian_vertices": ply_vertices(ply),
        "train_seconds": int(seconds_path.read_text()) if seconds_path.exists() else None,
    }

runs = []
if Path("$EXPORT_DIR/colmap_sparse_splat.ply").exists():
    runs.append(report_one("colmap_sparse", "$COLMAP_SPARSE_DATASET", "$COLMAP_MODEL_DIR", "$EXPORT_DIR/colmap_sparse_splat.ply"))
if Path("$EXPORT_DIR/lidar_init_splat.ply").exists():
    runs.append(report_one("lidar_init", "$LIDAR_DATASET", "$LIDAR_MODEL_DIR", "$EXPORT_DIR/lidar_init_splat.ply"))

report = {
    "iterations": int("$ITERATIONS"),
    "resolution": "$RESOLUTION",
    "target_points": int("$TARGET_POINTS"),
    "only": "$ONLY",
    "runs": runs,
}
out = Path("$REPORT_DIR") / "fastgs_summary.json"
out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
print(json.dumps(report, indent=2, ensure_ascii=False))
PY

echo "Done. SuperSplat PLY exports:"
echo "  $EXPORT_DIR/colmap_sparse_splat.ply"
echo "  $EXPORT_DIR/lidar_init_splat.ply"
