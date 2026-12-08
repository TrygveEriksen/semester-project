#!/usr/bin/env bash
# Paper-style evaluation over every 30 s sub-clip of the full bag, averaged.
#
#   mkdir -p ~/semester-project/full_bag_logs
#   nohup bash evaluation/run_full_bag_eval.sh > ~/semester-project/full_bag_logs/orchestrator.log 2>&1 &
#
# A  prepare: reconstruct.sh prepare per clip (conversion with timing + mounting calibration,
#    aux data), sequentially -> ncore-input/LongPath8mpsFinal_0_<start>s+30
# B  NuRec: evaluation/run_heldout.sh with INIT=instant and INIT=lidar per clip (every 10th
#    camera frame held out), once each clip is prepared; waits for earlier run_heldout jobs.
# C  Instant NuRec feed-forward over all clips (evaluation/instant-nurec/run_eval.py on a manifest):
#    pa-front and pa-multiview on NuRec's held-out frames, the chunk protocol and the STORM protocol.
# D  evaluation/summarize_full_bag.py -> nurec-output/full_bag_eval/summary.md
# Everything is resumable: finished clips/runs are skipped on a rerun.
set -uo pipefail
# Paths: WORK is the data root (the bag, ncore-input/, nurec-output/, caches),
# CODE is this repo. Both are overridable in the environment.
WORK="${WORK:-${HOME}/semester-project}"
CODE="$(cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.." && pwd)"
INSTANT_NUREC="${INSTANT_NUREC_REPO:-${WORK}/instant-nurec}"   # NVIDIA release + evaluation/instant-nurec/
cd "${WORK}"
STARTS="${STARTS:-0 30 60 90 120 150 180 210 240 270 300}"   # the bag is 336 s
DUR=30
LOGS="${LOGS:-${WORK}/full_bag_logs}"
EVAL="${OUTPUT_DIR:-${WORK}/nurec-output}/full_bag_eval"
mkdir -p "${LOGS}" "${EVAL}"
clip_dir() { echo "${WORK}/ncore-input/LongPath8mpsFinal_0_${1}s+${DUR}"; }
prepared() { [ -f "$(clip_dir "$1")/LongPath8mpsFinal_0.json" ] && ls "$(clip_dir "$1")"/*.aux.sseg.zarr.itar >/dev/null 2>&1; }
run_name() { if [ "$1" = 0 ]; then echo "longpath30_$2"; else echo "longpath_${1}s_$2"; fi; }
log() { echo "[$(date '+%F %T')] $*"; }

# --- A: prepare -------------------------------------------------------------
(
  for s in ${STARTS}; do
    prepared "${s}" && { log "prepare ${s}s: already prepared"; continue; }
    log "prepare ${s}s"
    CLIP_START_S="${s}" CLIP_DURATION_S="${DUR}" bash "${CODE}/pipeline/reconstruct.sh" prepare > "${LOGS}/prepare_${s}s.log" 2>&1 \
      && log "prepare ${s}s done" || log "prepare ${s}s FAILED (see ${LOGS}/prepare_${s}s.log)"
  done
  touch "${LOGS}/.prepare_done"
) &
PREPARE_PID=$!

# --- C: feed-forward Instant NuRec on all clips (after preparation) ----------
(
  until [ -f "${LOGS}/.prepare_done" ]; do sleep 60; done
  : > "${EVAL}/clips.lst"
  for s in ${STARTS}; do prepared "${s}" && echo "$(clip_dir "${s}")/LongPath8mpsFinal_0.json" >> "${EVAL}/clips.lst"; done
  ckpt() { echo "${INSTANT_NUREC}/checkpoints/pth/instant_nurec_${1//-/_}_1.1.0.pth"; }
  ff() {  # <run id> <model> <args...>
    local id="$1" model="$2"; shift 2
    [ -f "${EVAL}/${id}/summary.json" ] && { log "feed-forward ${id}: done earlier"; return; }
    log "feed-forward ${id}"
    INSTANT_NUREC_RUN_ID="${id}" INSTANT_NUREC_FULL_PT="$(ckpt "${model}")" \
      "${INSTANT_NUREC}/.venv/bin/python" "${INSTANT_NUREC}/run_eval.py" --model "${model}" \
      --ncore-path "${EVAL}/clips.lst" --output-dir "${EVAL}" "$@" > "${LOGS}/ff_${id}.log" 2>&1 \
      && log "feed-forward ${id} done" || log "feed-forward ${id} FAILED (see ${LOGS}/ff_${id}.log)"
  }
  ff instant_pafront_heldout pa-front --camera-id camera_front --target-frames 4:10
  ff instant_pamultiview_heldout pa-multiview --camera-id camera_front --camera-id camera_left \
    --camera-id camera_right --target-frames 4:10
  ff instant_pafront_chunk pa-front --camera-id camera_front --protocol chunk --target-stride 3
  ff instant_pafront_storm pa-front --camera-id camera_front --protocol storm
) &
FEEDFORWARD_PID=$!

# --- B: NuRec held-out runs --------------------------------------------------
while pgrep -f "evaluation/run_heldout.sh" >/dev/null; do sleep 60; done   # the 0 s runs started earlier
for pass in 1 2; do   # pass 2 retries failures once
  for s in ${STARTS}; do
    for init in instant lidar; do
      name="$(run_name "${s}" "${init}")"
      [ -f "${OUTPUT_DIR:-${WORK}/nurec-output}/heldout_${name}/eval/pa-front/summary.json" ] && continue
      until prepared "${s}" || [ -f "${LOGS}/.prepare_done" ]; do sleep 60; done
      prepared "${s}" || { log "NuRec ${name}: clip not prepared, skipped"; continue; }
      log "NuRec ${name} (pass ${pass})"
      INIT="${init}" bash "${CODE}/evaluation/run_heldout.sh" "${name}" "$(clip_dir "${s}")" > "${LOGS}/heldout_${name}.log" 2>&1 \
        && log "NuRec ${name} done" || log "NuRec ${name} FAILED (see ${LOGS}/heldout_${name}.log)"
    done
  done
done

wait "${PREPARE_PID}" "${FEEDFORWARD_PID}"
# --- D: summary ----------------------------------------------------------------
"${INSTANT_NUREC}/.venv/bin/python" "${CODE}/evaluation/summarize_full_bag.py" --starts ${STARTS} \
  --out "${EVAL}/summary.md" && log "summary: ${EVAL}/summary.md"
log "FULL_BAG_EVAL_DONE"
