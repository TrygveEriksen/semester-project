#!/usr/bin/env bash
# After evaluation/run_full_bag_eval.sh: the same held-out NuRec runs on NVIDIA's sample clip
# (Experiment 1: Instant NuRec + NuRec on NVIDIA data; Experiment 2 control: LiDAR init), then
# regenerate the full-bag summary. Kept as a file so its command line does not contain the
# run_heldout.sh path the orchestrator waits on.
set -uo pipefail
# Paths: WORK is the data root, CODE this repo; both overridable (see run_heldout.sh).
WORK="${WORK:-${HOME}/semester-project}"
CODE="$(cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.." && pwd)"
INSTANT_NUREC="${INSTANT_NUREC_REPO:-${WORK}/instant-nurec}"
LOGS="${LOGS:-${WORK}/full_bag_logs}"
cd "${WORK}"
LOG="${LOGS}/orchestrator.log"
until grep -q FULL_BAG_EVAL_DONE "${LOG}" 2>/dev/null; do sleep 300; done
CLIP="${INSTANT_NUREC}/demo_clip/clips/000da9de-0ee5-465a-9a2d-e7e91d3016bb"
for init in instant lidar; do
  name="nvidia_demo_${init}"
  [ -f "${OUTPUT_DIR:-${WORK}/nurec-output}/heldout_${name}/eval/pa-front/summary.json" ] && continue
  echo "[$(date '+%F %T')] NuRec ${name}" >> "${LOG}"
  eval_instant=0; [ "${init}" = instant ] && eval_instant=1
  INIT="${init}" EVAL_INSTANT="${eval_instant}" bash "${CODE}/evaluation/run_heldout.sh" "${name}" "${CLIP}" \
    > "${LOGS}/heldout_${name}.log" 2>&1 \
    && echo "[$(date '+%F %T')] NuRec ${name} done" >> "${LOG}" \
    || echo "[$(date '+%F %T')] NuRec ${name} FAILED" >> "${LOG}"
done
"${INSTANT_NUREC}/.venv/bin/python" "${CODE}/evaluation/summarize_full_bag.py" --starts 0 30 60 90 120 150 180 210 240 270 300 \
  --out "${OUTPUT_DIR:-${WORK}/nurec-output}/full_bag_eval/summary.md" > /dev/null 2>&1
echo "[$(date '+%F %T')] NVIDIA_EVAL_DONE" >> "${LOG}"
