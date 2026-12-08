#!/usr/bin/env bash
# After run_fisheye.sh: self-calibrated mounting rotations + NuRec free-pose calibration (aux on)
cd "${HOME}/semester-project"
until grep -q FISHEYE_DONE calib-check/run_fisheye.log 2>/dev/null; do sleep 60; done
until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 2048 ]; do sleep 60; done
echo "starting fe_rot_calib ($(date))"
CONFIG=configs/apps/AV/NV/3dgut_static_calib.yaml TRAIN_AUX=True \
  bash calib-check/run_variant.sh fe_rot_calib ncore-input-timing/fe_rot > calib-check/run_fe_rot_calib.log 2>&1
echo "fe_rot_calib EXIT=$? ($(date))"
echo FISHEYE2_DONE
