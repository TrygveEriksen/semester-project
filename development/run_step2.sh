#!/usr/bin/env bash
# Improvement experiments on the timing-fixed clip (baseline: disc196, 28.39 dB), one after
# another, each waiting for a free GPU: free-pose calibration, per-camera latency,
# 33 ms rolling-shutter readout, road-semantic config with aux data.
cd "${HOME}/semester-project"
run() {  # name dataset [CONFIG TRAIN_AUX]
  until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 2048 ]; do sleep 60; done
  echo "starting $1 ($(date))"
  CONFIG="${3:-configs/apps/AV/NV/3dgut_static.yaml}" TRAIN_AUX="${4:-False}" \
    bash calib-check/run_variant.sh "$1" "ncore-input-timing/$2" > "calib-check/run_$1.log" 2>&1
  echo "$1 EXIT=$? ($(date))"
}
run calib196 disc196 configs/apps/AV/NV/3dgut_static_calib.yaml True
run percam percam
run rs33 rs33
run roadsem196 disc196 configs/apps/AV/NV/3dgut_static_road_semantic.yaml True
echo STEP2_DONE
