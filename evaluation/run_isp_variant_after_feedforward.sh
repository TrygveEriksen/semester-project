#!/usr/bin/env bash
# Instant NuRec pa-front with the predicted ISP colour affine, on the same held-out frames as
# instant_pafront_heldout. Waits for all four feed-forward evaluations of run_full_bag_eval.sh so
# that at most one Instant NuRec job shares the GPU with NuRec training.
set -uo pipefail
# Paths: WORK is the data root, CODE this repo; both overridable (see run_heldout.sh).
WORK="${WORK:-${HOME}/semester-project}"
CODE="$(cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.." && pwd)"
INSTANT_NUREC="${INSTANT_NUREC_REPO:-${WORK}/instant-nurec}"
LOGS="${LOGS:-${WORK}/full_bag_logs}"
cd "${WORK}"
LOG="${LOGS}/orchestrator.log"
EVAL="${OUTPUT_DIR:-${WORK}/nurec-output}/full_bag_eval"
until [ -f "${EVAL}/instant_pafront_storm/summary.json" ] || grep -q "feed-forward instant_pafront_storm FAILED" "${LOG}" 2>/dev/null; do sleep 120; done
[ -f "${EVAL}/instant_pafront_heldout_isp/summary.json" ] && exit 0
echo "[$(date '+%F %T')] feed-forward instant_pafront_heldout_isp" >> "${LOG}"
INSTANT_NUREC_RUN_ID=instant_pafront_heldout_isp \
INSTANT_NUREC_FULL_PT="${INSTANT_NUREC}/checkpoints/pth/instant_nurec_pa_front_1.1.0.pth" \
  "${INSTANT_NUREC}/.venv/bin/python" "${INSTANT_NUREC}/run_eval.py" --model pa-front --ncore-path "${EVAL}/clips.lst" \
  --output-dir "${EVAL}" --camera-id camera_front --target-frames 4:10 --isp-affine \
  > "${LOGS}/ff_instant_pafront_heldout_isp.log" 2>&1 \
  && echo "[$(date '+%F %T')] feed-forward instant_pafront_heldout_isp done" >> "${LOG}" \
  || echo "[$(date '+%F %T')] feed-forward instant_pafront_heldout_isp FAILED" >> "${LOG}"
