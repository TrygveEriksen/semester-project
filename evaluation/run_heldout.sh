#!/usr/bin/env bash
# One NuRec experiment scored like the Instant NuRec paper, on frames NuRec never trains on.
#
#   INIT=instant bash evaluation/run_heldout.sh <name> <dataset dir>   # NuRec initialised from Instant NuRec
#   INIT=lidar   bash evaluation/run_heldout.sh <name> <dataset dir>   # NuRec's own lidar initialisation
#
# Every HOLDOUT_STEP-th camera frame (from HOLDOUT_START) is held out: NuRec's training frame
# sampler skips it (NVIDIA's NVS-benchmark recipe: camera_frame_sampler=holdout), val renders
# exactly those frames at full resolution, and evaluation/instant-nurec/score_renders.py scores them with
# the GT, ego/dynamic masks and metrics of run_eval.py, cropped like Instant NuRec's input
# (EVAL_VIEW). LiDAR frames are not held out. With EVAL_INSTANT=1 the feed-forward Instant
# NuRec model is also scored on the same frames (run_eval.py --target-frames).
#
# Outputs under nurec-output/heldout_<name>/: train/, val/, instant_init/ (INIT=instant),
# eval/<view>/summary.json (+ per_frame.csv, images/), eval/instant_feedforward/ (EVAL_INSTANT=1).
set -euo pipefail
NAME="$1"; DATASET_DIR="$(realpath "$2")"
# Paths: WORK is the data root (the bag, ncore-input/, nurec-output/, caches),
# CODE is this repo. Both are overridable in the environment.
WORK="${WORK:-${HOME}/semester-project}"
CODE="$(cd "$(dirname "$(realpath "${BASH_SOURCE[0]}")")/.." && pwd)"
INSTANT_NUREC="${INSTANT_NUREC_REPO:-${WORK}/instant-nurec}"   # NVIDIA release + evaluation/instant-nurec/
IMAGE=nvcr.io/nvidia/nre/nre-ga:26.04
INIT="${INIT:?set INIT=instant or INIT=lidar}"
HOLDOUT_START="${HOLDOUT_START:-4}"
HOLDOUT_STEP="${HOLDOUT_STEP:-10}"
SAMPLES="${SAMPLES:-60000}"                                            # pipeline default (fe_best_60k)
CONFIG="${CONFIG:-configs/apps/AV/NV/3dgut_static_calib.yaml}"         # pipeline default
TRAIN_AUX="${TRAIN_AUX:-True}"                                         # the calib config uses aux data
EXTRA_TRAIN_ARGS=(${EXTRA_TRAIN:-})
INSTANT_MODEL="${INSTANT_MODEL:-pa-multiview}"                         # Instant NuRec init, as reconstruct.sh
EVAL_VIEW="${EVAL_VIEW:-pa-front}"                                     # crop/resize renders like this profile
EVAL_INSTANT="${EVAL_INSTANT:-0}"
EVAL_INSTANT_MODEL="${EVAL_INSTANT_MODEL:-pa-front}"

JSON="$(cd "${DATASET_DIR}" && ls *.json | grep -v -E 'aux-meta|camera_stamps|world_anchor' | head -1)"
# Cameras and lidars unless CAM / LID are given: those nre-tools made aux data for
# (*.aux-meta.json; NuRec fails on a lidar without lidar-sseg), else all in the sequence JSON.
read -r ALL_CAM ALL_LID < <(python3 - "${DATASET_DIR}/${JSON}" <<'EOF'
import glob, json, os, sys
cams, lids = [], []
for store in json.load(open(sys.argv[1]))["component_stores"]:
    cams += list(store["components"].get("cameras", {}))
    lids += list(store["components"].get("lidars", {}))
for meta in glob.glob(os.path.join(os.path.dirname(sys.argv[1]), "*.aux-meta.json")):
    cli = json.load(open(meta)).get("cli", {})
    cams = [c for c in cams if c in cli.get("camera_ids", cams)]
    lids = [l for l in lids if l in cli.get("lidar_ids", lids)]
print("[" + ",".join(cams) + "]", "[" + ",".join(lids) + "]")
EOF
)
CAM="${CAM:-${ALL_CAM}}"; LID="${LID:-${ALL_LID}}"
if [[ "${CAM}" == *camera_front_wide_120fov* ]]; then
  INSTANT_CAMS=(); EVAL_INSTANT_CAMS=()     # NVIDIA rig: the profiles' default cameras
else
  INSTANT_CAMS=(--camera-id camera_front --camera-id camera_left --camera-id camera_right)
  EVAL_INSTANT_CAMS=(--camera-id camera_front)
fi

# Local weights for a profile (instant-nurec/checkpoints/pth), else the HF download.
ckpt_for() {
  local f; f="${INSTANT_NUREC}/checkpoints/$("${INSTANT_NUREC}/.venv/bin/python" -c \
    'import sys; from instant_nurec.pretrained import get_model_profile; print(get_model_profile(sys.argv[1]).filename)' "$1")"
  [ -f "${f}" ] && echo "${f}" || true
}

ROOT="${OUTPUT_DIR:-${WORK}/nurec-output}/heldout_${NAME}"
OUT="${ROOT}/train"; VAL_OUT="${ROOT}/val"; INIT_DIR="${ROOT}/instant_init"; EVAL_OUT="${ROOT}/eval"
export NGC_API_KEY="$(tr -d '\n\r' < "${NGC_TOKEN_FILE:-${WORK}/ngc_token.txt}")"
export HF_HOME="${WORK}/.cache/huggingface" TORCH_HOME="${WORK}/.cache/torch" XDG_CACHE_HOME="${WORK}/.cache"
ulimit -n "$(ulimit -Hn)"
mkdir -p "${OUT}" "${VAL_OUT}" "${INIT_DIR}" "${EVAL_OUT}"
echo "=== [${NAME}] INIT=${INIT} hold-out ${HOLDOUT_START}::${HOLDOUT_STEP} ${CONFIG} ${SAMPLES} samples, cameras ${CAM}, lidars ${LID} ($(date)) ==="

INIT_ARGS=()
if [ "${INIT}" = instant ]; then
  MAX_CHUNKS=$(python3 -c '
import json, math, sys
i = json.load(open(sys.argv[1]))["sequence_timestamp_interval_us"]
print(max(1, math.ceil((i["stop"] - i["start"]) / 1e6 / 13.5)))' "${DATASET_DIR}/${JSON}")
  echo "=== [${NAME}] Instant NuRec ${INSTANT_MODEL} init ($(date)) ==="
  INSTANT_NUREC_FULL_PT="$(ckpt_for "${INSTANT_MODEL}")" \
  "${INSTANT_NUREC}/.venv/bin/python" "${INSTANT_NUREC}/run_inference.py" --model "${INSTANT_MODEL}" \
    --ncore-path "${DATASET_DIR}/${JSON}" --output-dir "${INIT_DIR}/raw" "${INSTANT_CAMS[@]}" \
    --max-chunks "${MAX_CHUNKS}" --merge
  cp "$(find "${INIT_DIR}/raw" -name '*.ply' -printf '%T@ %p\n' | sort -n | tail -1 | cut -d' ' -f2-)" "${INIT_DIR}/merged.ply"
  INIT_ARGS=(model/gaussians/initialization@model.layers.background.initialization=nrm_ply
    model.layers.background.initialization.path=/workdir/instant_nurec/merged.ply
    model.layers.background.initialization.num_point_cloud_points=2000000
    model.layers.background.optimizers.0.params.positions.args.lr=5.06e-5)
elif [ "${INIT}" != lidar ]; then
  echo "INIT must be instant or lidar" >&2; exit 1
fi

HOLDOUT_ARGS=(
  dataset.val_camera_frame_start="${HOLDOUT_START}" dataset.val_camera_frame_step="${HOLDOUT_STEP}"
  dataset.samplers.batch_sampler.camera_frame_sampler.name=holdout
  ++dataset.samplers.batch_sampler.camera_frame_sampler.exclude_frames_start="${HOLDOUT_START}"
  ++dataset.samplers.batch_sampler.camera_frame_sampler.exclude_every_n_frames="${HOLDOUT_STEP}"
  ++dataset.samplers.batch_sampler.camera_frame_sampler.include_frames_start=null
  ++dataset.samplers.batch_sampler.camera_frame_sampler.include_every_n_frames=null
  # NuRec refuses a timestamp lidar sampler next to a non-timestamp camera one: all lidar frames train.
  dataset.samplers.batch_sampler.lidar_frame_sampler.name=holdout
  ++dataset.samplers.batch_sampler.lidar_frame_sampler.include_frames_start=0
  ++dataset.samplers.batch_sampler.lidar_frame_sampler.include_every_n_frames=1
  ++dataset.samplers.batch_sampler.lidar_frame_sampler.exclude_frames_start=null
  ++dataset.samplers.batch_sampler.lidar_frame_sampler.exclude_every_n_frames=null
  dataset.train_sequential_camera_frame_step=null
  dataset.train_sequential_camera_exclude_frame_start="${HOLDOUT_START}"
  dataset.train_sequential_camera_exclude_frame_step="${HOLDOUT_STEP}"
)
COMMON=(--shm-size=64g --rm --gpus all -e NGC_API_KEY -e HYDRA_FULL_ERROR=1 -e PYTHONUNBUFFERED=1
  --volume "${DATASET_DIR}:/workdir/dataset" --volume "${INIT_DIR}:/workdir/instant_nurec"
  --volume "${OUT}:/workdir/output")

echo "=== [${NAME}] train ($(date)) ==="
docker run "${COMMON[@]}" "${IMAGE}" main \
  --config-name="${CONFIG}" mode=train out_dir=/workdir/output \
  dataset.path="/workdir/dataset/${JSON}" dataset.camera_ids="${CAM}" dataset.lidar_ids="${LID}" \
  dataset.aux_data="${TRAIN_AUX}" "${HOLDOUT_ARGS[@]}" "${INIT_ARGS[@]}" "${EXTRA_TRAIN_ARGS[@]}" \
  dataset.n_samples_per_epoch="${SAMPLES}" \
  logger=dummy   # no USDZ artifacts (28 GB per 60k run); scoring only needs last.ckpt
RUN_ID="$(basename "$(dirname "$(dirname "$(find "${OUT}" -name last.ckpt -printf '%T@ %p\n' | sort -n | tail -1 | cut -d' ' -f2-)")")")"
grep -q "name: holdout" "${OUT}/${RUN_ID}/config/parsed.yaml" || { echo "hold-out sampler not in the training config" >&2; exit 1; }

echo "=== [${NAME}] val export of held-out frames ($(date)) ==="
docker run "${COMMON[@]}" --volume "${VAL_OUT}:/workdir/val_output" "${IMAGE}" main \
  --config-name="${CONFIG}" mode=val out_dir=/workdir/val_output \
  resume="/workdir/output/${RUN_ID}/checkpoints/last.ckpt" resume_weights_only=true \
  dataset.path="/workdir/dataset/${JSON}" dataset.camera_ids="${CAM}" dataset.lidar_ids="${LID}" dataset.aux_data=True \
  dataset.n_val_image_subsample=1 "${HOLDOUT_ARGS[@]:0:2}" \
  system.test.save_results=true system.test.save_videos=false \
  system.test.use_camera_name_dirs=true system.test.frame_naming=frame-end-timestamp logger=dummy
VAL_DIR="$(dirname "$(find "${VAL_OUT}" -path '*/val/metrics.yaml' -printf '%T@ %p\n' | sort -n | tail -1 | cut -d' ' -f2-)")"

echo "=== [${NAME}] score ($(date)) ==="
"${INSTANT_NUREC}/.venv/bin/python" "${INSTANT_NUREC}/score_renders.py" --renders "${VAL_DIR}" \
  --ncore-path "${DATASET_DIR}/${JSON}" --output-dir "${EVAL_OUT}" --name "${EVAL_VIEW}" --view "${EVAL_VIEW}"

if [ "${EVAL_INSTANT}" = 1 ]; then
  echo "=== [${NAME}] Instant NuRec ${EVAL_INSTANT_MODEL} feed-forward on the same frames ($(date)) ==="
  INSTANT_NUREC_RUN_ID=instant_feedforward INSTANT_NUREC_FULL_PT="$(ckpt_for "${EVAL_INSTANT_MODEL}")" \
  "${INSTANT_NUREC}/.venv/bin/python" "${INSTANT_NUREC}/run_eval.py" \
    --model "${EVAL_INSTANT_MODEL}" --ncore-path "${DATASET_DIR}/${JSON}" --output-dir "${EVAL_OUT}" \
    "${EVAL_INSTANT_CAMS[@]}" --protocol chunk --target-frames "${HOLDOUT_START}:${HOLDOUT_STEP}" --max-chunks 8
fi
echo "=== [${NAME}] DONE ($(date)) ==="
