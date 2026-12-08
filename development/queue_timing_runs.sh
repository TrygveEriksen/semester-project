#!/usr/bin/env bash
# Run the camera-timing experiments (control, fit, fit_lat110) once the GPU is free:
# first wait for the given PID (another GPU job) to exit, then before each run wait
# until under 2 GB of GPU memory is in use.
set -uo pipefail
WAIT_PID="${1:-}"
cd "${HOME}/semester-project"
if [ -n "${WAIT_PID}" ]; then
  echo "waiting for PID ${WAIT_PID} to exit ($(date))"
  while kill -0 "${WAIT_PID}" 2>/dev/null; do sleep 60; done
fi
for v in control fit fit_lat110; do
  until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 2048 ]; do sleep 60; done
  echo "starting ${v} ($(date))"
  bash calib-check/run_variant.sh "${v}" "ncore-input-timing/${v}" > "calib-check/run_${v}.log" 2>&1
  echo "${v} EXIT=$? ($(date))"
done
