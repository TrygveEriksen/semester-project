#!/usr/bin/env bash
# 60k best recipe with per-camera latencies (159-238 ms) instead of the shared 196 ms: does the turn penalty shrink?
cd "${HOME}/semester-project"
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 2048 ]; do sleep 60; done
echo "start ($(date))"
SAMPLES=60000 INIT=lidar CONFIG=configs/apps/AV/NV/3dgut_static_calib.yaml TRAIN_AUX=True \
  bash calib-check/run_variant.sh fe_percam_60k ncore-input-timing/fe_rot_percam > calib-check/run_fe_percam_60k.log 2>&1
echo "EXIT=$? ($(date))"
echo PERCAM60K_DONE
