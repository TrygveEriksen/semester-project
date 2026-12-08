#!/usr/bin/env bash
# After run_fisheye2.sh:
#   nvidia_lidarinit        control: NVIDIA's clip with lidar init instead of Instant NuRec
#                           (their Instant NuRec-init baseline: nvidia_demo_30k, 30.19 dB)
#   fe_rot_lidarinit        self-calibrated mounting rotations + lidar init
#   fe_rot_lidarinit_calib  ... + NuRec free-pose calibration (aux on)
cd "${HOME}/semester-project"
until grep -q FISHEYE2_DONE calib-check/run_fisheye2.log 2>/dev/null; do sleep 60; done
gpu_free() { until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 2048 ]; do sleep 60; done; }

gpu_free; echo "starting nvidia_lidarinit ($(date))"
(
set -euo pipefail
WORK="${HOME}/semester-project"
export NGC_API_KEY="$(tr -d '\n\r' < "${WORK}/ngc_token.txt")"
IMAGE=nvcr.io/nvidia/nre/nre-ga:26.04
CONFIG=configs/apps/AV/NV/3dgut_static.yaml
CLIPDIR="${WORK}/instant-nurec/demo_clip/clips/000da9de-0ee5-465a-9a2d-e7e91d3016bb"
JSON="pai_000da9de-0ee5-465a-9a2d-e7e91d3016bb.json"
OUT="${WORK}/nurec-output/nvidia_lidarinit"; VAL_OUT="${WORK}/nurec-output/nvidia_lidarinit_val"
CAM="[camera_front_wide_120fov,camera_cross_left_120fov,camera_cross_right_120fov,camera_front_tele_30fov,camera_rear_tele_30fov,camera_rear_left_70fov,camera_rear_right_70fov]"
LID="[lidar_top_360fov]"
mkdir -p "${OUT}" "${VAL_OUT}"
COMMON=(--shm-size=64g --rm --gpus all -e NGC_API_KEY -e HYDRA_FULL_ERROR=1 -e PYTHONUNBUFFERED=1
  --volume "${CLIPDIR}:/workdir/dataset" --volume "${OUT}:/workdir/output")
docker run "${COMMON[@]}" "${IMAGE}" main --config-name="${CONFIG}" mode=train out_dir=/workdir/output \
  dataset.path="/workdir/dataset/${JSON}" dataset.camera_ids="${CAM}" dataset.lidar_ids="${LID}" dataset.aux_data=False \
  dataset.n_samples_per_epoch=30000 \
  ++checkpoint.artifact.enabled=true ++checkpoint.artifact.checkpoint.enabled=true \
  ++checkpoint.artifact.nrend.enabled=false ++checkpoint.artifact.parsed_config.enabled=true \
  ++checkpoint.artifact.rig_trajectories.enabled=true ++checkpoint.artifact.sequence_tracks.enabled=true \
  logger=dummy
RUN_ID="$(basename "$(dirname "$(dirname "$(find "${OUT}" -name last.ckpt -printf '%T@ %p\n' | sort -n | tail -1 | cut -d' ' -f2-)")")")"
docker run "${COMMON[@]}" --volume "${VAL_OUT}:/workdir/val_output" "${IMAGE}" main \
  --config-name="${CONFIG}" mode=val out_dir=/workdir/val_output \
  resume="/workdir/output/${RUN_ID}/checkpoints/last.ckpt" resume_weights_only=true \
  dataset.path="/workdir/dataset/${JSON}" dataset.camera_ids="${CAM}" dataset.lidar_ids="${LID}" dataset.aux_data=True logger=dummy
VAL_METRICS="$(find "${VAL_OUT}" -path '*/val/metrics.yaml' -printf '%T@ %p\n' | sort -n | tail -1 | cut -d' ' -f2-)"
echo "=== [nvidia_lidarinit] RESULT ${VAL_METRICS} ==="
"${WORK}/ros2ncore/.venv/bin/python" "${WORK}/calib-check/val_summary.py" "${VAL_METRICS}"
) > calib-check/run_nvidia_lidarinit.log 2>&1
echo "nvidia_lidarinit EXIT=$? ($(date))"

gpu_free; echo "starting fe_rot_lidarinit ($(date))"
INIT=lidar bash calib-check/run_variant.sh fe_rot_lidarinit ncore-input-timing/fe_rot > calib-check/run_fe_rot_lidarinit.log 2>&1
echo "fe_rot_lidarinit EXIT=$? ($(date))"

gpu_free; echo "starting fe_rot_lidarinit_calib ($(date))"
INIT=lidar CONFIG=configs/apps/AV/NV/3dgut_static_calib.yaml TRAIN_AUX=True \
  bash calib-check/run_variant.sh fe_rot_lidarinit_calib ncore-input-timing/fe_rot > calib-check/run_fe_rot_lidarinit_calib.log 2>&1
echo "fe_rot_lidarinit_calib EXIT=$? ($(date))"
echo FISHEYE3_DONE
