#!/usr/bin/env bash
# Stages 0-2 shared by run_pipeline_carla.sh and run_pipeline_alpasim.sh, which
# source this file with their own arguments and then view the result:
#   source reconstruct.sh [all|view|prepare] [path/to/bag.mcap]
#   all  (default) — convert the .mcap to NCore (ros2ncore), generate NVIDIA aux data
#                    (nre-tools), then NuRec training (initialised from the lidar, or
#                    from Instant NuRec with NUREC_INIT=instant).
#   prepare        — only Stages 0 and 0.5 (conversion with timing/mounting
#                    calibration, aux data), e.g. to evaluate many clips of one bag.
#   view           — skip Stages 0-2 and use the newest existing last.usdz under
#                    nurec-output/. Useful for iterating on the viewer side without
#                    re-running the slow Instant NuRec + training stages.
# Leaves the trained scene's path in LATEST_USDZ.
# The .mcap defaults to LongPath8mpsFinal_0.mcap; it can also be set via MCAP_FILE.
# To reconstruct only part of the bag, set CLIP_DURATION_S (and optionally
# CLIP_START_S, both in seconds from the bag's start), e.g.
#   CLIP_DURATION_S=30 ./run_pipeline_carla.sh
# Stage 0.5 runs NVIDIA's aux-data generator (nre-tools: semantic segmentation,
# lidar segmentation/visibility) on the converted sequence, and Stage 2 then
# trains the free-pose calibration config. AUX_DATA=0 skips it and trains the
# plain static config; FORCE_AUX=1 regenerates the aux stores.
# Stage 0 also discovers the cameras' latency once per bag (camera_timing.py,
# cached as ncore-input/<bag>.camera_timing.yaml) for camera config entries left
# `auto` (CAMERA_TIMING=off skips that), and each camera's mounting rotation once
# per clip (lens_calibration.py, cached next to the clip's conversion as
# <dataset dir>.camera_calibration.yaml) for cameras whose config states none
# (CAMERA_CALIBRATION=off skips that).
# Defaults are the best measured on LongPath8mpsFinal_0 (30 s clip, 2026-11-24):
# discovered timing + mounting, lidar init, free-pose calib, 60k samples: 30.30 dB
# against 27.60 dB before any of it. Both are NuRec's own mode=val PSNR, which
# scores frames it trained on -- not a held-out score. The held-out numbers the
# report quotes come from evaluation/run_heldout.sh.
set -euo pipefail

STAGE="${1:-all}"
case "${STAGE}" in
  all|view|prepare) ;;
  *)
    echo "Usage: $0 [all|view|prepare]" >&2
    exit 1
    ;;
esac

# Instant NuRec's DataLoader workers hand every tensor back to the main process
# through a shared-memory file descriptor, so a long clip at full resolution
# needs thousands open at once — far past the usual 1024 soft limit ("Too many
# open files"). Raise the soft limit to the hard limit (no root needed).
ulimit -n "$(ulimit -Hn)"

export HYDRA_FULL_ERROR=1
export PYTHONFAULTHANDLER=1
export PYTHONUNBUFFERED=1

# --- Paths ---------------------------------------------------------------
# WORK is the data root: the bag, ncore-input/, nurec-output/ and the caches.
# The three repos default to sitting next to it. Override any of these in the
# environment to run on another machine; nothing else here assumes a location.
WORK="${WORK:-${HOME}/semester-project}"
CODE="$(cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.." && pwd)"   # this repo
INSTANT_NUREC_REPO="${INSTANT_NUREC_REPO:-${WORK}/instant-nurec}"   # NVIDIA release + evaluation/instant-nurec/
CONDA_ROOT="${CONDA_ROOT:-${HOME}/anaconda3}"

on_error() {
  echo ""
  echo "=== ERROR trap: diagnostic snapshot at $(date) ==="
  echo "--- df -h (all paths this job touches) ---"
  df -h "${HOME}" "${WORK}" /dev/shm 2>&1
  echo "--- free -h ---"
  free -h 2>&1
  echo "=== end diagnostic snapshot ==="
}
trap on_error ERR

# --- Stage 0 (ROS2 .mcap -> NCore v4, via the ros2ncore project) ------------
MCAP_FILE="$(realpath -m "${2:-${MCAP_FILE:-${WORK}/LongPath8mpsFinal_0.mcap}}")"
ROS2NCORE_REPO="${ROS2NCORE_REPO:-${WORK}/ros2ncore}"   # github.com/TrygveEriksen/ros2ncore
ROS2NCORE_CONFIG="${ROS2NCORE_CONFIG:-${ROS2NCORE_REPO}/config.example.yaml}"  # topic mapping for the bag
ROS2NCORE_VENV="${ROS2NCORE_REPO}/.venv"           # created on first run (gitignored in ros2ncore)
# Re-convert even if an up-to-date conversion of this .mcap already exists.
FORCE_CONVERT="${FORCE_CONVERT:-0}"
# Optional time window to convert (and so reconstruct); unset = the whole bag.
CLIP_START_S="${CLIP_START_S:-0}"
CLIP_DURATION_S="${CLIP_DURATION_S:-}"
CONVERT_WINDOW_ARGS=()
# ros2ncore names the sequence after the bag's file stem and writes a sidecar
# <SEQUENCE_ID>.json manifest next to the .ncore4*.zarr.itar store(s) — that
# manifest is what both Instant NuRec and NuRec training take as input.
SEQUENCE_ID="$(basename "${MCAP_FILE}" .mcap)"
DATASET_DIR="${WORK}/ncore-input/${SEQUENCE_ID}"
if [ "${CLIP_START_S}" != "0" ] || [ -n "${CLIP_DURATION_S}" ]; then
  CONVERT_WINDOW_ARGS=(--start-seconds "${CLIP_START_S}")
  if [ -n "${CLIP_DURATION_S}" ]; then
    CONVERT_WINDOW_ARGS+=(--duration-seconds "${CLIP_DURATION_S}")
  fi
  # One directory per window, so trimmed and full conversions never overwrite
  # (or get mistaken for) each other.
  DATASET_DIR="${DATASET_DIR}_${CLIP_START_S}s+${CLIP_DURATION_S:-end}"
fi
DATASET_JSON="${SEQUENCE_ID}.json"
# Ego trajectory from lidar odometry + IMU, georeferenced with GNSS (ros2ncore's
# lidar_odometry.py) instead of the bag's GNSS odometry, which is planar and too
# coarse for reconstruction. Computed once per bag (whole bag, whatever the clip
# window); also writes the motion-calibrated lidar mounting + clock offset.
# TRAJECTORY_SOURCE=gnss uses the bag's odometry as before.
TRAJECTORY_SOURCE="${TRAJECTORY_SOURCE:-lidar}"
TRAJECTORY_FILE="${WORK}/ncore-input/${SEQUENCE_ID}.traj.tum"
EXTRINSICS_FILE="${TRAJECTORY_FILE}.extrinsics.yaml"
# Camera timing (ros2ncore's camera_timing.py): the latency between the cameras' capture
# and their stamps, discovered from the whole bag by matching each camera's rotation (from
# its images) to the trajectory's, for config entries left `auto`. Computed once per bag
# like the trajectory, and reused for every clip. CAMERA_TIMING=off skips it (cameras
# then use only what the config states); FORCE_CAMERA_TIMING=1 rediscovers.
CAMERA_TIMING="${CAMERA_TIMING:-auto}"
FORCE_CAMERA_TIMING="${FORCE_CAMERA_TIMING:-0}"
CAMERA_TIMING_FILE="${WORK}/ncore-input/${SEQUENCE_ID}.camera_timing.yaml"
CAMERA_TIMING_STRIDE=10   # store every 10th camera frame of the whole-bag discovery conversion
# Camera mounting (ros2ncore's lens_calibration.py --fit rotation): each camera's rotation
# away from its configured (/tf_static) mounting, from epipolar consistency of its frames with
# the trajectory, for cameras whose config states no `rotation_correction_deg`. Per clip:
# the estimate differs between clips of one bag, so it is made from the clip reconstructed,
# on a stride-2 conversion of it (timing already applied). CAMERA_CALIBRATION=off skips it;
# FORCE_CAMERA_CALIBRATION=1 recomputes.
CAMERA_CALIBRATION="${CAMERA_CALIBRATION:-auto}"
FORCE_CAMERA_CALIBRATION="${FORCE_CAMERA_CALIBRATION:-0}"
CAMERA_CALIBRATION_FILE="${DATASET_DIR}.camera_calibration.yaml"
CAMERA_CALIBRATION_STRIDE=2   # pairs are then 2 stored (4 recorded) frames apart

# Stage 1 / NuRec's starting Gaussians: lidar (NuRec's own lidar_rig_trajectory init) or
# instant (Instant NuRec's feed-forward PLY, with NVIDIA's recipe of a low position LR).
# Lidar measured better on our clip (+0.60 dB) and on NVIDIA's own demo clip (+2.26 dB).
NUREC_INIT="${NUREC_INIT:-lidar}"
INSTANT_NUREC_DIR="${INSTANT_NUREC_REPO}/tmp/out"

INSTANT_NUREC_MODEL="pa-multiview"
# Sensor ids are the camera/lidar keys in ROS2NCORE_CONFIG. pa-multiview is a
# front + two side-facing camera model, so feed it the matching three.
INSTANT_NUREC_CAMERA_IDS=(--camera-id camera_front --camera-id camera_left --camera-id camera_right)

NGC_TOKEN_FILE="${NGC_TOKEN_FILE:-${WORK}/ngc_token.txt}"             # NGC API key, one line, no trailing newline issues
export NGC_API_KEY="$(tr -d '\n\r' < "${NGC_TOKEN_FILE}")"

# --- Stage 2 (NuRec training, via Docker instead of Apptainer) -------------
# Training samples (= steps). Viewing (CARLA or AlpaSim) needs a USDZ, which only NuRec
# writes (Instant NuRec writes a PLY), so Stage 2 always runs -- but a short run
# just packages Instant NuRec's Gaussians: densify/prune only start at step 500,
# so e.g. NUREC_SAMPLES=300 (~1-2 min) trains NuRec's sky model and color
# correction while leaving the Gaussians close to Instant NuRec's.
# 60k: +0.77 dB over 30k on our 30 s clip (visibly sharper), at ~2x the training time.
NUREC_SAMPLES="${NUREC_SAMPLES:-60000}"
NRE_TRAIN_IMAGE="nvcr.io/nvidia/nre/nre-ga:26.04"   # must match the tag used when building the old .sif

OUTPUT_DIR="${OUTPUT_DIR:-${WORK}/nurec-output}"

CAM_IDS="[camera_front,camera_left,camera_rear,camera_right]"
LIDAR_IDS="[lidar_top]"
# --- Stage 0.5 (NuRec auxiliary data, via NVIDIA's nre-tools container) -----
# https://docs.nvidia.com/nurec/archives/26.04/nurec/nurec-aux-data.html
# Writes <SEQUENCE_ID>.aux.<signal>.zarr.itar stores next to the NCore shard:
# NuRec's AuxShardDataLoader finds them by that name in the shard's directory
# (base name = shard file name up to its first '.'), so they go straight into
# DATASET_DIR. Stage 0 wipes that directory on re-conversion, so aux data can
# never outlive the conversion it was computed from.
NRE_TOOLS_IMAGE="nvcr.io/nvidia/nre/nre-tools-ga:26.04"   # same release as NRE_TRAIN_IMAGE
AUX_DATA="${AUX_DATA:-1}"            # 0 = skip Stage 0.5, train with dataset.aux_data=False
FORCE_AUX="${FORCE_AUX:-0}"          # 1 = regenerate even if up to date
# Per-signal toggles, mapped 1:1 onto nre_tools flags (defaults follow the docs).
AUX_SEG_BACKEND="${AUX_SEG_BACKEND:-mask2former}"   # none | mask2former
AUX_LIDAR_SEG_CAMVIS="${AUX_LIDAR_SEG_CAMVIS:-1}"   # lidar semantic labels + camera visibility (needs sseg)
# Automatic ego-mask estimation. Off: NuRec's camera_mask_sources defaults to
# [dataset, aux], so the hand-made masks ros2ncore stores (make_ego_masks.py)
# win anyway; turn on for a camera without one.
AUX_EGO_MASK="${AUX_EGO_MASK:-0}"
AUX_DEPTH_BACKEND="${AUX_DEPTH_BACKEND:-none}"       # none | depthanythingv2 (unused by the 3dgut_static* configs)
AUX_STAMP="${DATASET_DIR}/.aux-done"                  # records the flag set the stores were made with

# NCore config for Stage 2. With aux data: the NV static config plus free-pose
# calibration (per-frame sensor pose refinement; it needs the aux sky/road labels), which
# stacks with the discovered mounting rotations. The road-semantic config
# (3dgut_static_road_semantic.yaml) measured worse on our clip and is 3x slower.
# Without aux: the plain static config. Static either way: ros2ncore writes no object
# tracks, so there's nothing to model as dynamic. CONFIG_NAME overrides both.
if [ "${AUX_DATA}" = "1" ]; then
  CONFIG_NAME="${CONFIG_NAME:-configs/apps/AV/NV/3dgut_static_calib.yaml}"
  NUREC_AUX_DATA=True
else
  CONFIG_NAME="${CONFIG_NAME:-configs/apps/AV/NV/3dgut_static.yaml}"
  NUREC_AUX_DATA=False
fi

### ---------------------------------------------------------------------------

mkdir -p "${INSTANT_NUREC_DIR}" "${OUTPUT_DIR}"

export HF_HOME="${WORK}/.cache/huggingface"
export TORCH_HOME="${WORK}/.cache/torch"
export XDG_CACHE_HOME="${WORK}/.cache"
mkdir -p "${HF_HOME}" "${TORCH_HOME}" "${XDG_CACHE_HOME}"

if [ "${STAGE}" = "view" ]; then
  echo "=== Skipping Stages 0-2 (view); using newest existing last.usdz ==="
else

echo "=== Stage 0: converting ${MCAP_FILE} to NCore (ros2ncore) ==="

if [ ! -f "${MCAP_FILE}" ]; then
  echo "ERROR: .mcap file not found: ${MCAP_FILE}" >&2
  exit 1
fi

# Dedicated venv for the converter, built on the instant-nurec conda env's
# Python 3.11 (the system python3 is too new for nvidia-ncore's torch dependency).
if [ ! -x "${ROS2NCORE_VENV}/bin/python" ]; then
  echo "--- Creating ros2ncore venv at ${ROS2NCORE_VENV} ---"
  "${CONDA_ROOT}/envs/instant-nurec/bin/python" -m venv "${ROS2NCORE_VENV}"
fi
# (Re)install whenever requirements.txt changes, not just on venv creation.
ROS2NCORE_REQS_STAMP="${ROS2NCORE_VENV}/.requirements-installed"
if [ ! -f "${ROS2NCORE_REQS_STAMP}" ] || [ "${ROS2NCORE_REPO}/requirements.txt" -nt "${ROS2NCORE_REQS_STAMP}" ]; then
  "${ROS2NCORE_VENV}/bin/pip" install -r "${ROS2NCORE_REPO}/requirements.txt"
  touch "${ROS2NCORE_REQS_STAMP}"
fi

TRAJECTORY_ARGS=()
if [ "${TRAJECTORY_SOURCE}" = "lidar" ]; then
  if [ "${FORCE_CONVERT}" != "1" ] \
     && [ -f "${EXTRINSICS_FILE}" ] \
     && [ "${TRAJECTORY_FILE}" -nt "${MCAP_FILE}" ] \
     && [ "${TRAJECTORY_FILE}" -nt "${ROS2NCORE_CONFIG}" ] \
     && [ "${TRAJECTORY_FILE}" -nt "${ROS2NCORE_REPO}/lidar_odometry.py" ]; then
    echo "Up-to-date lidar trajectory found at ${TRAJECTORY_FILE}, skipping."
  else
    echo "--- Lidar odometry trajectory (whole bag) -> ${TRAJECTORY_FILE} ---"
    mkdir -p "$(dirname "${TRAJECTORY_FILE}")"
    (cd "${ROS2NCORE_REPO}" && "${ROS2NCORE_VENV}/bin/python" lidar_odometry.py \
      --bag "${MCAP_FILE}" \
      --config "${ROS2NCORE_CONFIG}" \
      --output "${TRAJECTORY_FILE}")
  fi
  TRAJECTORY_ARGS=(--trajectory-file "${TRAJECTORY_FILE}" --extrinsics-file "${EXTRINSICS_FILE}")
fi
# Records which trajectory the conversion used, so switching TRAJECTORY_SOURCE re-converts
TRAJECTORY_STAMP="${DATASET_DIR}/.trajectory-${TRAJECTORY_SOURCE}"

CAMERA_TIMING_ARGS=()
if [ "${CAMERA_TIMING}" != "off" ]; then
  if [ "${FORCE_CAMERA_TIMING}" != "1" ] \
     && [ -f "${CAMERA_TIMING_FILE}" ] \
     && [ "${CAMERA_TIMING_FILE}" -nt "${MCAP_FILE}" ] \
     && [ "${CAMERA_TIMING_FILE}" -nt "${ROS2NCORE_CONFIG}" ] \
     && [ "${CAMERA_TIMING_FILE}" -nt "${ROS2NCORE_REPO}/ros2_to_ncore.py" ] \
     && [ "${CAMERA_TIMING_FILE}" -nt "${ROS2NCORE_REPO}/camera_timing.py" ] \
     && { [ "${TRAJECTORY_SOURCE}" != "lidar" ] || [ "${CAMERA_TIMING_FILE}" -nt "${TRAJECTORY_FILE}" ]; }; then
    echo "Up-to-date camera timing found at ${CAMERA_TIMING_FILE}, skipping."
  else
    # The whole bag (turns and speed changes separate latency from yaw), every
    # CAMERA_TIMING_STRIDE-th camera frame, with no latency applied: camera_timing.py
    # measures it from there
    CAMERA_TIMING_WORK="${WORK}/ncore-input/${SEQUENCE_ID}.camera_timing_work"
    echo "--- Camera timing discovery (whole bag) -> ${CAMERA_TIMING_FILE} ---"
    rm -rf "${CAMERA_TIMING_WORK}" "${CAMERA_TIMING_FILE}"
    mkdir -p "${CAMERA_TIMING_WORK}"
    "${ROS2NCORE_VENV}/bin/python" "${ROS2NCORE_REPO}/ros2_to_ncore.py" \
      --root-dir "${MCAP_FILE}" \
      --output-dir "${CAMERA_TIMING_WORK}" \
      --config "${ROS2NCORE_CONFIG}" \
      --camera-frame-stride "${CAMERA_TIMING_STRIDE}" \
      "${TRAJECTORY_ARGS[@]}"
    "${ROS2NCORE_VENV}/bin/python" "${ROS2NCORE_REPO}/camera_timing.py" \
      --sequence "${CAMERA_TIMING_WORK}/${DATASET_JSON}" \
      --config "${ROS2NCORE_CONFIG}" \
      --output "${CAMERA_TIMING_FILE}"
    rm -rf "${CAMERA_TIMING_WORK}"
  fi
  CAMERA_TIMING_ARGS=(--camera-timing-file "${CAMERA_TIMING_FILE}")
fi

CAMERA_CALIBRATION_ARGS=()
if [ "${CAMERA_CALIBRATION}" != "off" ]; then
  if [ "${FORCE_CAMERA_CALIBRATION}" != "1" ] \
     && [ -f "${CAMERA_CALIBRATION_FILE}" ] \
     && [ "${CAMERA_CALIBRATION_FILE}" -nt "${MCAP_FILE}" ] \
     && [ "${CAMERA_CALIBRATION_FILE}" -nt "${ROS2NCORE_CONFIG}" ] \
     && [ "${CAMERA_CALIBRATION_FILE}" -nt "${ROS2NCORE_REPO}/ros2_to_ncore.py" ] \
     && [ "${CAMERA_CALIBRATION_FILE}" -nt "${ROS2NCORE_REPO}/lens_calibration.py" ] \
     && { [ "${TRAJECTORY_SOURCE}" != "lidar" ] || [ "${CAMERA_CALIBRATION_FILE}" -nt "${TRAJECTORY_FILE}" ]; } \
     && { [ "${CAMERA_TIMING}" = "off" ] || [ "${CAMERA_CALIBRATION_FILE}" -nt "${CAMERA_TIMING_FILE}" ]; }; then
    echo "Up-to-date camera mounting calibration found at ${CAMERA_CALIBRATION_FILE}, skipping."
  else
    # This clip, every CAMERA_CALIBRATION_STRIDE-th camera frame, timing applied but no
    # mounting correction: lens_calibration.py measures it from there
    CAMERA_CALIBRATION_WORK="${DATASET_DIR}.camera_calibration_work"
    echo "--- Camera mounting calibration (this clip) -> ${CAMERA_CALIBRATION_FILE} ---"
    rm -rf "${CAMERA_CALIBRATION_WORK}" "${CAMERA_CALIBRATION_FILE}"
    mkdir -p "${CAMERA_CALIBRATION_WORK}"
    "${ROS2NCORE_VENV}/bin/python" "${ROS2NCORE_REPO}/ros2_to_ncore.py" \
      --root-dir "${MCAP_FILE}" \
      --output-dir "${CAMERA_CALIBRATION_WORK}" \
      --config "${ROS2NCORE_CONFIG}" \
      --camera-frame-stride "${CAMERA_CALIBRATION_STRIDE}" \
      "${CONVERT_WINDOW_ARGS[@]}" \
      "${TRAJECTORY_ARGS[@]}" \
      "${CAMERA_TIMING_ARGS[@]}"
    (cd "${ROS2NCORE_REPO}" && "${ROS2NCORE_VENV}/bin/python" lens_calibration.py \
      --sequence "${CAMERA_CALIBRATION_WORK}/${DATASET_JSON}" \
      --fit rotation --pair-gap 2 --every 1 \
      --output "${CAMERA_CALIBRATION_FILE}")
    rm -rf "${CAMERA_CALIBRATION_WORK}"
  fi
  CAMERA_CALIBRATION_ARGS=(--camera-calibration-file "${CAMERA_CALIBRATION_FILE}")
fi

# Skip the (slow) conversion when this .mcap was already converted and
# neither it, the topic-mapping config, the converter, the trajectory, the
# camera timing nor the mounting calibration has changed since.
if [ "${FORCE_CONVERT}" != "1" ] \
   && [ -f "${DATASET_DIR}/${DATASET_JSON}" ] \
   && [ -f "${TRAJECTORY_STAMP}" ] \
   && [ "${DATASET_DIR}/${DATASET_JSON}" -nt "${MCAP_FILE}" ] \
   && [ "${DATASET_DIR}/${DATASET_JSON}" -nt "${ROS2NCORE_CONFIG}" ] \
   && [ "${DATASET_DIR}/${DATASET_JSON}" -nt "${ROS2NCORE_REPO}/ros2_to_ncore.py" ] \
   && { [ "${TRAJECTORY_SOURCE}" != "lidar" ] || [ "${DATASET_DIR}/${DATASET_JSON}" -nt "${TRAJECTORY_FILE}" ]; } \
   && { [ "${CAMERA_TIMING}" = "off" ] || [ "${DATASET_DIR}/${DATASET_JSON}" -nt "${CAMERA_TIMING_FILE}" ]; } \
   && { [ "${CAMERA_CALIBRATION}" = "off" ] || [ "${DATASET_DIR}/${DATASET_JSON}" -nt "${CAMERA_CALIBRATION_FILE}" ]; }; then
  echo "Up-to-date conversion found at ${DATASET_DIR}/${DATASET_JSON}, skipping (FORCE_CONVERT=1 to redo)."
else
  rm -rf "${DATASET_DIR}"
  mkdir -p "${DATASET_DIR}"
  "${ROS2NCORE_VENV}/bin/python" "${ROS2NCORE_REPO}/ros2_to_ncore.py" \
    --root-dir "${MCAP_FILE}" \
    --output-dir "${DATASET_DIR}" \
    --config "${ROS2NCORE_CONFIG}" \
    "${CONVERT_WINDOW_ARGS[@]}" \
    "${TRAJECTORY_ARGS[@]}" \
    "${CAMERA_TIMING_ARGS[@]}" \
    "${CAMERA_CALIBRATION_ARGS[@]}"
  touch "${TRAJECTORY_STAMP}"
fi

if [ ! -f "${DATASET_DIR}/${DATASET_JSON}" ]; then
  echo "ERROR: ros2ncore did not produce ${DATASET_DIR}/${DATASET_JSON}" >&2
  exit 1
fi
echo "NCore sequence ready at ${DATASET_DIR}/${DATASET_JSON}"

if [ "${AUX_DATA}" = "1" ]; then
  echo "=== Stage 0.5: NuRec auxiliary data (nre-tools, via Docker) ==="

  # Sensor ids for nre_tools, from the same lists Stage 2 trains on.
  AUX_SENSOR_ARGS=()
  for cam in $(tr -d '[]' <<< "${CAM_IDS}" | tr ',' ' '); do AUX_SENSOR_ARGS+=(--camera-id="${cam}"); done
  for lid in $(tr -d '[]' <<< "${LIDAR_IDS}" | tr ',' ' '); do AUX_SENSOR_ARGS+=(--lidar-id="${lid}"); done
  AUX_FLAGS=(
    --segmentation-backend="${AUX_SEG_BACKEND}" --no-seg-logits
    --depth-backend="${AUX_DEPTH_BACKEND}"
  )
  if [ "${AUX_LIDAR_SEG_CAMVIS}" = "1" ]; then AUX_FLAGS+=(--lidar-seg-camvis); else AUX_FLAGS+=(--no-lidar-seg-camvis); fi
  if [ "${AUX_EGO_MASK}" = "1" ]; then AUX_FLAGS+=(--ego-mask); else AUX_FLAGS+=(--no-ego-mask); fi
  # What the stores on disk were generated with; a change in sensors or flags
  # (not just a newer conversion) regenerates them.
  AUX_SIGNATURE="${NRE_TOOLS_IMAGE} ${AUX_SENSOR_ARGS[*]} ${AUX_FLAGS[*]}"

  if [ "${FORCE_AUX}" != "1" ] \
     && [ -f "${AUX_STAMP}" ] \
     && [ "${AUX_STAMP}" -nt "${DATASET_DIR}/${DATASET_JSON}" ] \
     && [ "$(cat "${AUX_STAMP}")" = "${AUX_SIGNATURE}" ]; then
    echo "Up-to-date aux data found in ${DATASET_DIR}, skipping (FORCE_AUX=1 to redo)."
  else
    if ! docker image inspect "${NRE_TOOLS_IMAGE}" >/dev/null 2>&1; then
      echo "--- Logging in to nvcr.io and pulling ${NRE_TOOLS_IMAGE} ---"
      docker login nvcr.io -u '$oauthtoken' --password-stdin <<< "${NGC_API_KEY}"
      docker pull "${NRE_TOOLS_IMAGE}"
    fi
    # Stale stores from an earlier flag set would still be picked up by the
    # loader (and can trip its sequence/shard consistency checks), so clear them.
    rm -f "${AUX_STAMP}" "${DATASET_DIR}/${SEQUENCE_ID}".aux.* "${DATASET_DIR}/${SEQUENCE_ID}".aux-meta.json
    docker run --shm-size=2g --rm --gpus all \
      -e NGC_API_KEY="${NGC_API_KEY}" \
      --volume "${DATASET_DIR}:/workdir/dataset" \
      "${NRE_TOOLS_IMAGE}" \
      ncore-aux-data \
      --dataset-path="/workdir/dataset/${DATASET_JSON}" \
      --output-dir=/workdir/dataset \
      "${AUX_SENSOR_ARGS[@]}" \
      "${AUX_FLAGS[@]}" \
      --zarr-store-type=itar \
      --num-threads=auto \
      --store-meta
    if ! ls "${DATASET_DIR}/${SEQUENCE_ID}".aux.*.zarr.itar >/dev/null 2>&1; then
      echo "ERROR: nre-tools produced no ${SEQUENCE_ID}.aux.*.zarr.itar in ${DATASET_DIR}" >&2
      exit 1
    fi
    printf '%s' "${AUX_SIGNATURE}" > "${AUX_STAMP}"
  fi
  echo "--- aux stores ---"
  ls -lh "${DATASET_DIR}/${SEQUENCE_ID}".aux.*
fi

if [ "${STAGE}" = "prepare" ]; then
  echo "=== prepare: ${DATASET_DIR} is ready; skipping Stages 1-2 ==="
  return 0 2>/dev/null || exit 0
fi

NUREC_INIT_ARGS=()
if [ "${NUREC_INIT}" = "instant" ]; then
# Instant NuRec processes at most --max-chunks chunks of 13.5 s each (default 8,
# ~108 s) and silently drops the rest of a longer clip, so size it to cover the
# whole sequence unless INSTANT_NUREC_MAX_CHUNKS overrides it.
if [ -z "${INSTANT_NUREC_MAX_CHUNKS:-}" ]; then
  INSTANT_NUREC_MAX_CHUNKS=$("${ROS2NCORE_VENV}/bin/python" -c '
import json, math, sys
i = json.load(open(sys.argv[1]))["sequence_timestamp_interval_us"]
print(max(1, math.ceil((i["stop"] - i["start"]) / 1e6 / 13.5)))
' "${DATASET_DIR}/${DATASET_JSON}")
fi
echo "Instant NuRec --max-chunks ${INSTANT_NUREC_MAX_CHUNKS}"

echo "=== Stage 1: Instant NuRec (fast initialization pass) ==="

source "${CONDA_ROOT}/etc/profile.d/conda.sh"
conda activate instant-nurec
source "${INSTANT_NUREC_REPO}/.venv/bin/activate"

nvidia-smi

python "${INSTANT_NUREC_REPO}/run_inference.py" \
  --model "${INSTANT_NUREC_MODEL}" \
  --ncore-path "${DATASET_DIR}/${DATASET_JSON}" \
  --output-dir "${INSTANT_NUREC_DIR}/raw" \
  "${INSTANT_NUREC_CAMERA_IDS[@]}" \
  --max-chunks "${INSTANT_NUREC_MAX_CHUNKS}" \
  --merge

deactivate
conda deactivate

# Instant NuRec writes to <output_dir>/<run_id>/ply/<sequence_id>/<sequence_id>.ply
# (exact run_id/sequence_id subfolders vary per run), and old runs accumulate
# under raw/, so stage the newest .ply (the one this run just produced) as
# merged.ply.
PLY_FILE=$(find "${INSTANT_NUREC_DIR}/raw" -name "*.ply" -printf '%T@ %p\n' | sort -n | tail -n 1 | cut -d' ' -f2-)
if [ -z "${PLY_FILE}" ]; then
  echo "ERROR: Instant NuRec did not produce a .ply file" >&2
  exit 1
fi
cp "${PLY_FILE}" "${INSTANT_NUREC_DIR}/merged.ply"
echo "Instant NuRec output staged at ${INSTANT_NUREC_DIR}/merged.ply (from ${PLY_FILE})"
NUREC_INIT_ARGS=(
  model/gaussians/initialization@model.layers.background.initialization=nrm_ply
  model.layers.background.initialization.path=/workdir/instant_nurec/merged.ply
  model.layers.background.initialization.num_point_cloud_points=2000000
  model.layers.background.optimizers.0.params.positions.args.lr=5.06e-5
)
else
  echo "=== Stage 1: skipped (NUREC_INIT=${NUREC_INIT}: NuRec initialises from the lidar) ==="
fi

echo "=== Stage 2: NuRec training (init: ${NUREC_INIT}, ${NUREC_SAMPLES} samples, ${CONFIG_NAME}, via Docker) ==="

# https://docs.nvidia.com/nurec/nurec/reconstruct-av-scene.html — "Instant NuRec"
# section. The container needs NGC_API_KEY itself (not just docker-login auth to
# pull it); without it the entrypoint takes a different internal code path and
# fails on --config-name with a confusing "pycena_run_cc" error instead of
# actually training. (NGC_API_KEY is exported near the top of this script.)

# Pull the image once (skips cleanly if already present locally).
if ! docker image inspect "${NRE_TRAIN_IMAGE}" >/dev/null 2>&1; then
  echo "--- Logging in to nvcr.io and pulling ${NRE_TRAIN_IMAGE} ---"
  docker login nvcr.io -u '$oauthtoken' --password-stdin <<< "${NGC_API_KEY}"
  docker pull "${NRE_TRAIN_IMAGE}"
fi

# No Apptainer-style overlay/writable-tmpfs dance needed here: Docker
# containers already get their own disk-backed writable layer, and
# --shm-size is a real flag (unlike Apptainer, where /dev/shm is just
# whatever the host gives it).
# dataset.aux_data: load the Stage 0.5 stores (sseg/lidar-seg/camvis) from the
# dataset directory; False when AUX_DATA=0, as ros2ncore itself writes none.
# checkpoint.artifact.*: export the .usdz Stage 3 views (what the prod configs'
# apps/prod/options/artifact=default sets; the AV configs only save .ckpt files).
# logger=dummy: the AV configs otherwise log to Weights & Biases, which needs a login.
docker run --shm-size=64g --rm --gpus all \
  -e NGC_API_KEY="${NGC_API_KEY}" \
  -e HYDRA_FULL_ERROR \
  -e PYTHONFAULTHANDLER \
  -e PYTHONUNBUFFERED \
  --volume "${DATASET_DIR}:/workdir/dataset" \
  --volume "${OUTPUT_DIR}:/workdir/output" \
  --volume "${INSTANT_NUREC_DIR}:/workdir/instant_nurec" \
  "${NRE_TRAIN_IMAGE}" \
  main \
  --config-name="${CONFIG_NAME}" \
  mode=train \
  out_dir=/workdir/output \
  dataset.path="/workdir/dataset/${DATASET_JSON}" \
  dataset.camera_ids="${CAM_IDS}" \
  dataset.lidar_ids="${LIDAR_IDS}" \
  dataset.aux_data="${NUREC_AUX_DATA}" \
  "${NUREC_INIT_ARGS[@]}" \
  dataset.n_samples_per_epoch="${NUREC_SAMPLES}" \
  ++checkpoint.artifact.enabled=true \
  ++checkpoint.artifact.checkpoint.enabled=true \
  ++checkpoint.artifact.nrend.enabled=false \
  ++checkpoint.artifact.parsed_config.enabled=true \
  ++checkpoint.artifact.rig_trajectories.enabled=true \
  ++checkpoint.artifact.sequence_tracks.enabled=true \
  logger=dummy

fi  # STAGE = all

echo "=== Inspecting results ==="

# NuRec training writes its artifacts to <out_dir>/<run_id>/artifacts/*.usdz
# (periodic checkpoints named by step, plus last.usdz). List whatever run(s)
# were produced and sanity-check the newest artifact's contents without
# needing a full USD toolchain installed.
if [ "${NUREC_INIT}" = "instant" ]; then
  echo "--- Instant NuRec point cloud ---"
  ls -lh "${INSTANT_NUREC_DIR}/merged.ply"
fi

echo ""
echo "--- NuRec training artifacts ---"
find "${OUTPUT_DIR}" -name "*.usdz" -printf '%T@ %p\n' | sort -n | awk '{$1=""; print}'

LATEST_USDZ=$(find "${OUTPUT_DIR}" -name "last.usdz" -printf '%T@ %p\n' | sort -n | tail -n 1 | cut -d' ' -f2-)
if [ -z "${LATEST_USDZ}" ]; then
  echo "ERROR: no last.usdz found under ${OUTPUT_DIR} — nothing to view." >&2
  exit 1
fi
echo ""
echo "--- Contents of latest checkpoint: ${LATEST_USDZ} ---"
unzip -l "${LATEST_USDZ}" | head -30
