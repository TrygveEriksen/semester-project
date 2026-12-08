#!/usr/bin/env bash
# One timing experiment on our own clip, scored like gsval_baseline_noaux2:
# Instant NuRec init -> NuRec 30k training (CONFIG, default 3dgut_static) -> mode=val.
# Usage: run_variant.sh <name> <dataset_dir containing LongPath8mpsFinal_0.json + aux stores>
# Outputs: nurec-output/timing_<name>{,_val}, Instant NuRec under instant-nurec/tmp/timing_<name>.
set -euo pipefail
NAME="$1"; DATASET_DIR="$(realpath "$2")"
WORK="${HOME}/semester-project"
JSON=LongPath8mpsFinal_0.json
IMAGE=nvcr.io/nvidia/nre/nre-ga:26.04
CONFIG="${CONFIG:-configs/apps/AV/NV/3dgut_static.yaml}"   # e.g. 3dgut_static_calib.yaml
TRAIN_AUX="${TRAIN_AUX:-False}"                             # True for configs that use aux data
EXTRA_TRAIN_ARGS=(${EXTRA_TRAIN:-})                          # extra hydra overrides for training only
SAMPLES="${SAMPLES:-30000}"                                 # training images (steps)
INIT="${INIT:-nrm}"                                         # nrm: Instant NuRec PLY; lidar: the config's own (lidar) init
CAM="${CAM:-[camera_front,camera_left,camera_rear,camera_right]}"   # cameras to train/score on
LID="[lidar_top]"
INIT_DIR="${WORK}/instant-nurec/tmp/timing_${NAME}"
OUT="${WORK}/nurec-output/timing_${NAME}"
VAL_OUT="${WORK}/nurec-output/timing_${NAME}_val"
export NGC_API_KEY="$(tr -d '\n\r' < "${WORK}/ngc_token.txt")"
export HF_HOME="${WORK}/.cache/huggingface" TORCH_HOME="${WORK}/.cache/torch" XDG_CACHE_HOME="${WORK}/.cache"
ulimit -n "$(ulimit -Hn)"
mkdir -p "${INIT_DIR}" "${OUT}" "${VAL_OUT}"

INIT_ARGS=()
if [ "${INIT}" = nrm ]; then
echo "=== [${NAME}] Instant NuRec ($(date)) ==="
MAX_CHUNKS=$("${WORK}/ros2ncore/.venv/bin/python" -c '
import json, math, sys
i = json.load(open(sys.argv[1]))["sequence_timestamp_interval_us"]
print(max(1, math.ceil((i["stop"] - i["start"]) / 1e6 / 13.5)))' "${DATASET_DIR}/${JSON}")
(
  source /home/tryger/anaconda3/etc/profile.d/conda.sh
  conda activate instant-nurec
  source "${WORK}/instant-nurec/.venv/bin/activate"
  python "${WORK}/instant-nurec/run_inference.py" --model pa-multiview \
    --ncore-path "${DATASET_DIR}/${JSON}" --output-dir "${INIT_DIR}/raw" \
    --camera-id camera_front --camera-id camera_left --camera-id camera_right \
    --max-chunks "${MAX_CHUNKS}" --merge
)
cp "$(find "${INIT_DIR}/raw" -name '*.ply' -printf '%T@ %p\n' | sort -n | tail -1 | cut -d' ' -f2-)" "${INIT_DIR}/merged.ply"
INIT_ARGS=(model/gaussians/initialization@model.layers.background.initialization=nrm_ply
  model.layers.background.initialization.path=/workdir/instant_nurec/merged.ply
  model.layers.background.initialization.num_point_cloud_points=2000000
  model.layers.background.optimizers.0.params.positions.args.lr=5.06e-5)
fi

COMMON=(--shm-size=64g --rm --gpus all -e NGC_API_KEY -e HYDRA_FULL_ERROR=1 -e PYTHONUNBUFFERED=1
  --volume "${DATASET_DIR}:/workdir/dataset" --volume "${INIT_DIR}:/workdir/instant_nurec"
  --volume "${OUT}:/workdir/output")

echo "=== [${NAME}] train ${SAMPLES} ($(date)) ==="
docker run "${COMMON[@]}" "${IMAGE}" main \
  --config-name="${CONFIG}" mode=train out_dir=/workdir/output \
  dataset.path="/workdir/dataset/${JSON}" dataset.camera_ids="${CAM}" dataset.lidar_ids="${LID}" \
  dataset.aux_data="${TRAIN_AUX}" \
  "${INIT_ARGS[@]}" "${EXTRA_TRAIN_ARGS[@]}" \
  dataset.n_samples_per_epoch="${SAMPLES}" \
  ++checkpoint.artifact.enabled=true ++checkpoint.artifact.checkpoint.enabled=true \
  ++checkpoint.artifact.nrend.enabled=false ++checkpoint.artifact.parsed_config.enabled=true \
  ++checkpoint.artifact.rig_trajectories.enabled=true ++checkpoint.artifact.sequence_tracks.enabled=true \
  logger=dummy
RUN_ID="$(basename "$(dirname "$(dirname "$(find "${OUT}" -name last.ckpt -printf '%T@ %p\n' | sort -n | tail -1 | cut -d' ' -f2-)")")")"

echo "=== [${NAME}] val ($(date)) ==="
docker run "${COMMON[@]}" --volume "${VAL_OUT}:/workdir/val_output" "${IMAGE}" main \
  --config-name="${CONFIG}" mode=val out_dir=/workdir/val_output \
  resume="/workdir/output/${RUN_ID}/checkpoints/last.ckpt" resume_weights_only=true \
  dataset.path="/workdir/dataset/${JSON}" dataset.camera_ids="${CAM}" dataset.lidar_ids="${LID}" \
  dataset.aux_data=True logger=dummy
VAL_METRICS="$(find "${VAL_OUT}" -path '*/val/metrics.yaml' -printf '%T@ %p\n' | sort -n | tail -1 | cut -d' ' -f2-)"
echo "=== [${NAME}] RESULT ${VAL_METRICS} ==="
"${WORK}/ros2ncore/.venv/bin/python" "${WORK}/calib-check/val_summary.py" "${VAL_METRICS}"
echo "=== [${NAME}] DONE ($(date)) ==="
