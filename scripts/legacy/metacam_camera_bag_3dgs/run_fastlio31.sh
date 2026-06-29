#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

FASTLIO31_IMAGE="${FASTLIO31_IMAGE:-metacam/fast_lio2:edu2}"
ROS_NOETIC_IMAGE="${ROS_NOETIC_IMAGE:-metacam_ros:noetic-mcap}"
FASTLIO_STARTUP_WAIT_SEC="${FASTLIO_STARTUP_WAIT_SEC:-10}"
ODOM_TOPIC="${FASTLIO_ODOM_TOPIC:-/Odometry}"

usage() {
  cat >&2 <<USAGE
Usage: scripts/run_fastlio31.sh <dataset_dir>

Expected dataset layout:
  <dataset_dir>/data/data_raw.mcap
  <dataset_dir>/info/calibration.json

Outputs:
  <dataset_dir>/intermediate/rosbag_input/data_0.bag
  <dataset_dir>/outputs/fastlio/fastlio_odom.bag
  <dataset_dir>/outputs/fastlio/camera.bag
  <dataset_dir>/outputs/fastlio/colored_pointcloud.ply
  <dataset_dir>/outputs/fastlio/colored_pointcloud.pcd
  <dataset_dir>/outputs/fastlio/scans.pcd

Environment:
  FASTLIO31_IMAGE              default: metacam/fast_lio2:edu2
  ROS_NOETIC_IMAGE             default: metacam_ros:noetic-mcap, informational on zhjserver
  FASTLIO_STARTUP_WAIT_SEC     default: 10
  FASTLIO_ODOM_TOPIC           default: /Odometry
USAGE
}

log() {
  printf '[metacam] %s\n' "$*"
}

die() {
  printf '[metacam] ERROR: %s\n' "$*" >&2
  exit 1
}

resolve_path() {
  python3 -c 'import pathlib, sys; print(pathlib.Path(sys.argv[1]).expanduser().resolve())' "$1"
}

require_file() {
  local path="$1"
  [[ -f "$path" ]] || die "Missing required file: $path"
}

if [[ $# -ne 1 ]]; then
  usage
  exit 1
fi

command -v python3 >/dev/null 2>&1 || die "python3 is required"
command -v docker >/dev/null 2>&1 || die "docker is required"

DOCKER=(docker)
if ! docker info >/dev/null 2>&1; then
  if command -v sudo >/dev/null 2>&1 && sudo -n docker info >/dev/null 2>&1; then
    DOCKER=(sudo docker)
  else
    die "Docker daemon is not reachable. Try adding the user to the docker group or run with sudo."
  fi
fi

if ! "${DOCKER[@]}" image inspect "${FASTLIO31_IMAGE}" >/dev/null 2>&1; then
  cat >&2 <<EOF_IMAGE
[metacam] ERROR: Docker image not found: ${FASTLIO31_IMAGE}
[metacam] zhjserver currently expects the existing image metacam/fast_lio2:edu2.
[metacam] Available FastLIO-like images:
EOF_IMAGE
  "${DOCKER[@]}" images --format '  {{.Repository}}:{{.Tag}} {{.Size}}' | grep -E 'fast_lio|fastlio|metacam' >&2 || true
  exit 1
fi

DATASET_DIR="$(resolve_path "$1")"
[[ -d "${DATASET_DIR}" ]] || die "Dataset directory does not exist: ${DATASET_DIR}"

INPUT_MCAP="${DATASET_DIR}/data/data_raw.mcap"
INPUT_CALIB="${DATASET_DIR}/info/calibration.json"
INTERMEDIATE_DIR="${DATASET_DIR}/intermediate"
ROSBAG_DIR="${INTERMEDIATE_DIR}/rosbag_input"
ROSBAG_PATH="${ROSBAG_DIR}/data_0.bag"
OUTPUTS_DIR="${DATASET_DIR}/outputs"
FASTLIO_OUT_DIR="${OUTPUTS_DIR}/fastlio"
FASTLIO_ODOM_BAG="${FASTLIO_OUT_DIR}/fastlio_odom.bag"
FASTLIO_ODOM_ACTIVE="${FASTLIO_OUT_DIR}/fastlio_odom.bag.active"
CAMERA_BAG="${FASTLIO_OUT_DIR}/camera.bag"
FASTLIO_LOG="${FASTLIO_OUT_DIR}/fastlio31_run.log"
MCAP2ROSBAG_SCRIPT="${REPO_ROOT}/scripts/metacam/mcap2rosbag.py"
CAMERA_BAG_SCRIPT="${REPO_ROOT}/scripts/metacam/make_camera_bag_from_lio_odom.py"
PCD_TO_PLY_SCRIPT="${REPO_ROOT}/scripts/metacam/pcd_to_ply.py"

require_file "${INPUT_MCAP}"
require_file "${INPUT_CALIB}"
require_file "${MCAP2ROSBAG_SCRIPT}"
require_file "${CAMERA_BAG_SCRIPT}"
require_file "${PCD_TO_PLY_SCRIPT}"

log "dataset: ${DATASET_DIR}"
log "clearing old FastLIO outputs and rosbag"
mkdir -p "${ROSBAG_DIR}" "${FASTLIO_OUT_DIR}"
rm -f "${ROSBAG_PATH}"
find "${FASTLIO_OUT_DIR}" -mindepth 1 -maxdepth 1 -exec rm -rf -- {} +

log "converting MCAP to ROS1 bag"
python3 "${MCAP2ROSBAG_SCRIPT}" \
  --input "${INPUT_MCAP}" \
  --output "${ROSBAG_PATH}"
[[ -s "${ROSBAG_PATH}" ]] || die "ROS bag was not created: ${ROSBAG_PATH}"

CONTAINER="metacam_fastlio31_oneclick_$(date +%s)_$$"
cleanup() {
  set +e
  if "${DOCKER[@]}" inspect "${CONTAINER}" >/dev/null 2>&1; then
    "${DOCKER[@]}" exec "${CONTAINER}" bash -lc "source /opt/ros/melodic/setup.bash; rosnode kill /fastlio_odom_recorder >/dev/null 2>&1 || true" >/dev/null 2>&1
    "${DOCKER[@]}" exec "${CONTAINER}" bash -lc "pkill -INT -f 'roslaunch /root/run.launch' || true" >/dev/null 2>&1
    "${DOCKER[@]}" rm -f "${CONTAINER}" >/dev/null 2>&1 || true
  fi
}
trap cleanup INT TERM EXIT

log "starting FastLIO container; detailed log: ${FASTLIO_LOG}"
"${DOCKER[@]}" run --rm --net=host --gpus all \
  --name "${CONTAINER}" \
  -v "${FASTLIO_OUT_DIR}:/root/out" \
  -v "${FASTLIO_OUT_DIR}:/root/catkin_ws/src/FAST_LIO/PCD" \
  -d "${FASTLIO31_IMAGE}" \
  bash -lc "source /opt/ros/melodic/setup.bash && source /root/catkin_ws/devel/setup.bash && sed -i 's/default=\"20250629\"/default=\".\"/g' /root/catkin_ws/src/lidar_add_rgb/launch/lidar_add_rgb_mono.launch /root/catkin_ws/src/lidar_add_rgb/launch/fast_lio_with_rgb.launch && roslaunch /root/run.launch" >/dev/null

log "waiting for ${ODOM_TOPIC}"
for _ in $(seq 1 120); do
  if "${DOCKER[@]}" exec "${CONTAINER}" bash -lc "source /opt/ros/melodic/setup.bash && rostopic list 2>/dev/null | grep -qx '${ODOM_TOPIC}'"; then
    break
  fi
  sleep 1
done

if ! "${DOCKER[@]}" exec "${CONTAINER}" bash -lc "source /opt/ros/melodic/setup.bash && rostopic list 2>/dev/null | grep -qx '${ODOM_TOPIC}'"; then
  "${DOCKER[@]}" logs --tail 160 "${CONTAINER}" >&2 || true
  die "Timed out waiting for ${ODOM_TOPIC}"
fi

log "recording FastLIO odometry"
"${DOCKER[@]}" exec -d "${CONTAINER}" bash -lc \
  "source /opt/ros/melodic/setup.bash && source /root/catkin_ws/devel/setup.bash && rosbag record -O /root/out/fastlio_odom.bag '${ODOM_TOPIC}' __name:=fastlio_odom_recorder"

sleep 2
if ! "${DOCKER[@]}" exec "${CONTAINER}" bash -lc "source /opt/ros/melodic/setup.bash && rosnode list | grep -qx /fastlio_odom_recorder"; then
  die "Recorder node did not start"
fi

log "playing rosbag"
"${DOCKER[@]}" run --rm --net=host \
  -v "${ROSBAG_DIR}:/bag:ro" \
  "${FASTLIO31_IMAGE}" \
  bash -lc "source /opt/ros/melodic/setup.bash && source /root/catkin_ws/devel/setup.bash && rosbag play --quiet /bag/data_0.bag"

log "stopping odom recorder"
"${DOCKER[@]}" exec "${CONTAINER}" bash -lc "source /opt/ros/melodic/setup.bash && rosnode kill /fastlio_odom_recorder"
for _ in $(seq 1 120); do
  [[ -f "${FASTLIO_ODOM_BAG}" && ! -e "${FASTLIO_ODOM_ACTIVE}" ]] && break
  sleep 1
done
[[ -f "${FASTLIO_ODOM_BAG}" && ! -e "${FASTLIO_ODOM_ACTIVE}" ]] || die "Failed to finalize odom bag: ${FASTLIO_ODOM_BAG}"

log "stopping FastLIO and saving point clouds"
"${DOCKER[@]}" exec "${CONTAINER}" bash -lc "pkill -INT -f 'roslaunch /root/run.launch' || true"
for _ in $(seq 1 300); do
  running="$("${DOCKER[@]}" inspect -f '{{.State.Running}}' "${CONTAINER}" 2>/dev/null || echo false)"
  [[ "${running}" != "true" ]] && break
  sleep 1
done
"${DOCKER[@]}" logs "${CONTAINER}" > "${FASTLIO_LOG}" 2>&1 || true
cleanup
trap - INT TERM EXIT

log "building camera.bag from FastLIO odometry"
python3 "${CAMERA_BAG_SCRIPT}" \
  --odom-bag "${FASTLIO_ODOM_BAG}" \
  --odom-topic "${ODOM_TOPIC}" \
  --calibration "${INPUT_CALIB}" \
  --output "${CAMERA_BAG}" \
  --force

[[ -s "${CAMERA_BAG}" ]] || die "camera.bag was not created: ${CAMERA_BAG}"

COLORED_PCD_PATH="$(find "${FASTLIO_OUT_DIR}" -maxdepth 1 -type f -name colored_pointcloud.pcd -print -quit)"
[[ -n "${COLORED_PCD_PATH}" ]] || die "colored_pointcloud.pcd was not created under ${FASTLIO_OUT_DIR}"
COLORED_PLY_PATH="$(find "${FASTLIO_OUT_DIR}" -maxdepth 1 -type f -name colored_pointcloud.ply -print -quit)"

RAW_PCD_PATH="$(find "${FASTLIO_OUT_DIR}" -maxdepth 1 -type f -name 'scans*.pcd' -print -quit)"
[[ -n "${RAW_PCD_PATH}" ]] || die "FastLIO raw PCD was not created under ${FASTLIO_OUT_DIR}"

if ! head -n 20 "${COLORED_PCD_PATH}" | grep -q '^DATA binary$'; then
  die "Colored PCD exists but is not binary: ${COLORED_PCD_PATH}"
fi
if ! head -n 20 "${RAW_PCD_PATH}" | grep -q '^DATA binary$'; then
  die "FastLIO raw PCD exists but is not binary: ${RAW_PCD_PATH}"
fi

if [[ -z "${COLORED_PLY_PATH}" ]]; then
  COLORED_PLY_PATH="${FASTLIO_OUT_DIR}/colored_pointcloud.ply"
  log "converting colored PCD to PLY: ${COLORED_PLY_PATH}"
  python3 "${PCD_TO_PLY_SCRIPT}" \
    --input "${COLORED_PCD_PATH}" \
    --output "${COLORED_PLY_PATH}"
fi
[[ -s "${COLORED_PLY_PATH}" ]] || die "colored_pointcloud.ply was not created: ${COLORED_PLY_PATH}"

log "done"
log "rosbag: ${ROSBAG_PATH}"
log "FastLIO log: ${FASTLIO_LOG}"
log "FastLIO odom bag: ${FASTLIO_ODOM_BAG}"
log "camera bag: ${CAMERA_BAG}"
log "colored point cloud PLY: ${COLORED_PLY_PATH}"
log "colored point cloud: ${COLORED_PCD_PATH}"
log "FastLIO raw point cloud: ${RAW_PCD_PATH}"
