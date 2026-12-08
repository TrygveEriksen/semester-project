#!/usr/bin/env bash
# Instant NuRec pa-front on NVIDIA's demo clip under the chunk protocol: the "This work (NVIDIA clip)"
# row of Tab. fullbag_protocols, read by summarize_full_bag.py from
# nurec-output/instant_eval/demo_clip_pafront_dynamic/summary.json.
#
# Run by hand on 1 Dec 2026 from instant-nurec/ as
#   INSTANT_NUREC_FULL_PT=$PWD/checkpoints/pth/instant_nurec_pa_front_1.1.0.pth INSTANT_NUREC_RUN_ID=demo_clip_pafront_dynamic \
#     .venv/bin/python run_eval.py --model pa-front --ncore-path demo_clip/clips/000da9de-0ee5-465a-9a2d-e7e91d3016bb/pai_000da9de-0ee5-465a-9a2d-e7e91d3016bb.json \
#     --output-dir ../nurec-output/instant_eval --protocol clip --dynamic-layer
# Since then "clip" was renamed "chunk" and the dynamic layer became the default (--dynamic-layer is
# gone), so the command below is that run with today's flags.
set -uo pipefail
# Paths: WORK is the data root, CODE this repo; both overridable (see run_heldout.sh).
WORK="${WORK:-${HOME}/semester-project}"
CODE="$(cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.." && pwd)"
INSTANT_NUREC="${INSTANT_NUREC_REPO:-${WORK}/instant-nurec}"
cd "${WORK}"
CLIP="${INSTANT_NUREC}"/demo_clip/clips/000da9de-0ee5-465a-9a2d-e7e91d3016bb/pai_000da9de-0ee5-465a-9a2d-e7e91d3016bb.json
[ -f "${OUTPUT_DIR:-${WORK}/nurec-output}/instant_eval/demo_clip_pafront_dynamic/summary.json" ] && { echo "done earlier"; exit 0; }
INSTANT_NUREC_RUN_ID=demo_clip_pafront_dynamic \
INSTANT_NUREC_FULL_PT="${INSTANT_NUREC}/checkpoints/pth/instant_nurec_pa_front_1.1.0.pth" \
  "${INSTANT_NUREC}/.venv/bin/python" "${INSTANT_NUREC}/run_eval.py" --model pa-front --ncore-path "${CLIP}" \
  --output-dir "${OUTPUT_DIR:-${WORK}/nurec-output}/instant_eval" --protocol chunk \
  > "${OUTPUT_DIR:-${WORK}/nurec-output}/instant_eval_demo_clip_dynamic.log" 2>&1
