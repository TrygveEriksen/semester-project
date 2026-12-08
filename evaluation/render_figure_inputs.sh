#!/usr/bin/env bash
# Instant NuRec renders behind Fig. fig:renders (the "Instant NuRec" column): pa-front re-run on the
# four frames picked by select_figure_frames.py (figure_frames.json), with --save-renders so that
# make_render_figures.py can tile them. --target-frames <frame>:10000000 selects that single frame.
# Commands as run on 2 Dec 2026 from ~/semester-project, with the paths made overridable.
set -uo pipefail
WORK="${WORK:-${HOME}/semester-project}"
INSTANT_NUREC="${INSTANT_NUREC_REPO:-${WORK}/instant-nurec}"
OUT="${OUTPUT_DIR:-${WORK}/nurec-output}"
CKPT="${INSTANT_NUREC}/checkpoints/pth/instant_nurec_pa_front_1.1.0.pth"
cd "${WORK}"
INSTANT_NUREC_RUN_ID=nvidia_straight INSTANT_NUREC_FULL_PT="${CKPT}" "${INSTANT_NUREC}/.venv/bin/python" "${INSTANT_NUREC}/run_eval.py" --model pa-front --ncore-path "${INSTANT_NUREC}"/demo_clip/clips/000da9de-0ee5-465a-9a2d-e7e91d3016bb/pai_000da9de-0ee5-465a-9a2d-e7e91d3016bb.json --output-dir "${OUT}/full_bag_eval/figure_renders"  --target-frames 344:10000000 --save-images 0 --save-renders > "${OUT}"/full_bag_eval/figure_renders_nvidia_straight.log 2>&1; echo "nvidia_straight exit=$?"
INSTANT_NUREC_RUN_ID=nvidia_turn INSTANT_NUREC_FULL_PT="${CKPT}" "${INSTANT_NUREC}/.venv/bin/python" "${INSTANT_NUREC}/run_eval.py" --model pa-front --ncore-path "${INSTANT_NUREC}"/demo_clip/clips/000da9de-0ee5-465a-9a2d-e7e91d3016bb/pai_000da9de-0ee5-465a-9a2d-e7e91d3016bb.json --output-dir "${OUT}/full_bag_eval/figure_renders"  --target-frames 204:10000000 --save-images 0 --save-renders > "${OUT}"/full_bag_eval/figure_renders_nvidia_turn.log 2>&1; echo "nvidia_turn exit=$?"
INSTANT_NUREC_RUN_ID=longpath_straight INSTANT_NUREC_FULL_PT="${CKPT}" "${INSTANT_NUREC}/.venv/bin/python" "${INSTANT_NUREC}/run_eval.py" --model pa-front --ncore-path "${WORK}"/ncore-input/LongPath8mpsFinal_0_180s+30/LongPath8mpsFinal_0.json --output-dir "${OUT}/full_bag_eval/figure_renders" --camera-id camera_front --target-frames 694:10000000 --save-images 0 --save-renders > "${OUT}"/full_bag_eval/figure_renders_longpath_straight.log 2>&1; echo "longpath_straight exit=$?"
INSTANT_NUREC_RUN_ID=longpath_turn INSTANT_NUREC_FULL_PT="${CKPT}" "${INSTANT_NUREC}/.venv/bin/python" "${INSTANT_NUREC}/run_eval.py" --model pa-front --ncore-path "${WORK}"/ncore-input/LongPath8mpsFinal_0_150s+30/LongPath8mpsFinal_0.json --output-dir "${OUT}/full_bag_eval/figure_renders" --camera-id camera_front --target-frames 734:10000000 --save-images 0 --save-renders > "${OUT}"/full_bag_eval/figure_renders_longpath_turn.log 2>&1; echo "longpath_turn exit=$?"
