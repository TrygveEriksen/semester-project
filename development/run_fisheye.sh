#!/usr/bin/env bash
# Fisheye experiments on the timing-fixed clip (baseline: disc196, 28.39 dB), one after
# another, each waiting for a free GPU:
#   fe_rot        mounting rotations from lens_calibration self-calibration (rotation only)
#   fe_lensrot    shared fitted lens (f 835, k1, k2) + mounting rotations
#   fe_periph60   field angles beyond 60 deg masked out (a 120 deg camera, like NVIDIA's)
#   fe_lidarinit  lidar initialization instead of Instant NuRec (feed-forward, NVIDIA-trained)
cd "${HOME}/semester-project"
run() {  # name dataset [INIT]
  until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 2048 ]; do sleep 60; done
  echo "starting $1 ($(date))"
  INIT="${3:-nrm}" bash calib-check/run_variant.sh "$1" "ncore-input-timing/$2" > "calib-check/run_$1.log" 2>&1
  echo "$1 EXIT=$? ($(date))"
}
run fe_rot fe_rot
run fe_lensrot fe_lensrot
run fe_periph60 fe_periph60
run fe_lidarinit disc196 lidar
echo FISHEYE_DONE
