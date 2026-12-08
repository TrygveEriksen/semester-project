#!/usr/bin/env bash
set -euo pipefail

# Usage: ./run_pipeline_alpasim.sh [all|view] [path/to/bag.mcap]
#   all  (default) — convert the .mcap to NCore (ros2ncore), generate NVIDIA aux data
#                    (nre-tools), initialise the Gaussians (NUREC_INIT=lidar by
#                    default; =instant runs Instant NuRec feed-forward instead),
#                    then NuRec training, then simulate the result in AlpaSim.
#   view           — skip straight to Stage 3, simulating the newest existing
#                    last.usdz under nurec-output/.
# ALPASIM_MODE picks what Stage 3 does with the scene:
#   replay (default) — the ego follows the recorded trajectory (no policy);
#                      checks that the scene loads and renders in AlpaSim.
#   novel            — replay, rendering camera_front moved off its recorded
#                      mounting: one run and video per NOVEL_OFFSETS entry,
#                      "dx,dy,dz" meters in the rig frame (x forward, y left,
#                      z up). The default starts with 0,0,0, the recorded view.
#   vavam            — closed loop: the DRIVER policy drives after a warmup on
#                      the recorded trajectory, starting VAVAM_START_S seconds
#                      into the clip (default 0). Scored only up to where it
#                      first strays 1 m from the recorded path.
#   openloop         — the ego follows the recorded trajectory for the whole
#                      clip while the DRIVER policy plans at every step;
#                      openloop_report.py scores the plans against what the car
#                      actually did (policy quality on the best-rendered views).
# In vavam and openloop mode, DRIVER picks the policy:
#   vavam (default)  — VaVAM on camera_front. VAVAM_MODEL (B, default, or L)
#                      picks its size and VAVAM_CONTEXT the frames it sees per
#                      decision (2 Hz; AlpaSim's preset uses 1, the model's own
#                      default is 8).
#   transfuser       — TransFuser (LTFv6, AlpaSim's plugin) on all 4 cameras
#                      plus the ego's speed; see project/transfuser.yaml.
# e.g. ALPASIM_MODE=vavam ./run_pipeline_alpasim.sh view
#      DRIVER=transfuser ALPASIM_MODE=openloop ./run_pipeline_alpasim.sh view
#      ALPASIM_MODE=novel NOVEL_OFFSETS="0,0,0 0,-1,0" ./run_pipeline_alpasim.sh view
# Stages 0-2 live in reconstruct.sh (shared with run_pipeline_carla.sh); see it
# for the environment variables they take (MCAP_FILE, CLIP_*, NUREC_SAMPLES,
# AUX_DATA/FORCE_AUX for the NVIDIA aux-data step, CONFIG_NAME, ...).
source "$(dirname "$(realpath "$0")")/reconstruct.sh" "$@"

# --- Stage 3 (simulate the trained scenario in AlpaSim) ---------------------
ALPASIM_MODE="${ALPASIM_MODE:-replay}"
case "${ALPASIM_MODE}" in
  replay|novel|vavam|openloop) ;;
  *)
    echo "ERROR: ALPASIM_MODE must be replay, novel, vavam or openloop, not '${ALPASIM_MODE}'" >&2
    exit 1
    ;;
esac
ALPASIM_REPO="${ALPASIM_REPO:-${WORK}/alpasim}"          # stock github.com/NVlabs/alpasim checkout, never modified
ALPASIM_CONFIG_DIR="${CODE}/simulators/alpasim_config"   # our Hydra config overlay (project/<mode>.yaml)
# AlpaSim's renderer and physics glob every .usdz under the scene directory and
# refuse duplicate scene ids -- and every run of a bag shares one (the bag's
# file stem) -- so stage just the scene being simulated in a directory of its own.
ALPASIM_SCENES_DIR="${ALPASIM_SCENES_DIR:-${WORK}/alpasim-scenes}"
# VaVAM weights (driver=vavam's default is VaVAM-B). Replay mode needs them too:
# the driver service is started either way, just never asked to drive.
VAVAM_MODEL="${VAVAM_MODEL:-B}"
case "${VAVAM_MODEL}" in
  B) VAVAM_WEIGHTS=VAM_width_1024_pretrained_139k.pt ;;
  L) VAVAM_WEIGHTS=VAM_width_2048_pretrained_139k.pt ;;
  *)
    echo "ERROR: VAVAM_MODEL must be B or L, not '${VAVAM_MODEL}'" >&2
    exit 1
    ;;
esac
VAVAM_CHECKPOINT="${ALPASIM_REPO}/data/drivers/vavam/${VAVAM_WEIGHTS}"
VAVAM_CONTEXT="${VAVAM_CONTEXT:-1}"
DRIVER="${DRIVER:-vavam}"
case "${ALPASIM_MODE}" in
  vavam|openloop) ;;
  *) DRIVER=vavam ;;  # replay/novel still start a driver, never asked to drive
esac
TRANSFUSER_PLUGIN_CONFIGS="${ALPASIM_REPO}/plugins/transfuser_driver/alpasim_transfuser/configs"
TRANSFUSER_WEIGHTS_DIR="${ALPASIM_REPO}/data/drivers/transfuser"
case "${DRIVER}" in
  vavam)
    DRIVER_ARGS=(driver=vavam
      "driver.model.checkpoint_path=/mnt/drivers/vavam/${VAVAM_WEIGHTS}"
      "driver.inference.context_length=${VAVAM_CONTEXT}")
    DRIVER_LABEL="vavam${VAVAM_MODEL}-ctx${VAVAM_CONTEXT}"
    CLOSED_LOOP_PROJECT=vavam
    OPEN_LOOP_PROJECT=openloop
    ;;
  transfuser)
    DRIVER_ARGS=(driver=transfuser)
    DRIVER_LABEL=transfuser
    CLOSED_LOOP_PROJECT=transfuser
    OPEN_LOOP_PROJECT=transfuser_openloop
    ;;
  *)
    echo "ERROR: DRIVER must be vavam or transfuser, not '${DRIVER}'" >&2
    exit 1
    ;;
esac
ALPASIM_LOG_DIR="${ALPASIM_OUTPUT_DIR:-${WORK}/alpasim-output}/$(date +%Y%m%d-%H%M%S)-${ALPASIM_MODE}"
case "${ALPASIM_MODE}" in
  vavam|openloop) ALPASIM_LOG_DIR+="-${DRIVER_LABEL}" ;;
esac
ALPASIM_BASE_IMAGE="alpasim-base:$(sed -n 's/^version = "\(.*\)"/\1/p' "${ALPASIM_REPO}/pyproject.toml" | head -n 1)"
VAVAM_START_S="${VAVAM_START_S:-0}"
read -r -a NOVEL_OFFSETS <<< "${NOVEL_OFFSETS:-0,0,0 0,0.5,0 0,1,0 0,2,0 0,0,0.5}"
### ---------------------------------------------------------------------------

echo "=== Stage 3: simulating ${LATEST_USDZ} in AlpaSim (${ALPASIM_MODE}) ==="

if ! docker info >/dev/null 2>&1; then
  echo "ERROR: current shell can't talk to the Docker daemon." >&2
  exit 1
fi

if [ ! -f "${ALPASIM_REPO}/pyproject.toml" ]; then
  echo "ERROR: no AlpaSim checkout at ${ALPASIM_REPO}" >&2
  echo "  git clone https://github.com/NVlabs/alpasim.git ${ALPASIM_REPO}" >&2
  exit 1
fi

# Host-side setup for the wizard only (it generates and runs the docker compose
# project; the services themselves run from images compose builds). Unlike
# AlpaSim's setup_local_env.sh this skips utils_rs, which the wizard doesn't
# use, so no Rust toolchain is needed on the host.
ALPASIM_SETUP_STAMP="${ALPASIM_REPO}/.venv/.wizard-installed"
if [ ! -f "${ALPASIM_SETUP_STAMP}" ] || [ "${ALPASIM_REPO}/pyproject.toml" -nt "${ALPASIM_SETUP_STAMP}" ]; then
  echo "--- Setting up the AlpaSim wizard in ${ALPASIM_REPO}/.venv ---"
  (cd "${ALPASIM_REPO}" && uv sync --extra wizard)
  # As setup_local_env.sh does. No --extra here: in src/grpc it would apply
  # to the alpasim-grpc package, which has none; uv run keeps what the sync
  # above installed.
  (cd "${ALPASIM_REPO}/src/grpc" && uv run compile-protos)
  touch "${ALPASIM_SETUP_STAMP}"
fi

if [ "${DRIVER}" = "transfuser" ]; then
  # Weights as AlpaSim's docs name them (config.json must sit next to them).
  if [ ! -f "${TRANSFUSER_WEIGHTS_DIR}/model_0060.pth" ]; then
    echo "--- Downloading TransFuser (LTFv6, longpollehn/tfv6_navsim) weights ---"
    mkdir -p "${TRANSFUSER_WEIGHTS_DIR}"
    for f in config.json model_0060.pth; do
      curl -fsSL --retry 3 -o "${TRANSFUSER_WEIGHTS_DIR}/${f}" \
        "https://huggingface.co/longpollehn/tfv6_navsim/resolve/main/${f}"
    done
  fi
  # The driver image with the plugin installed, on top of the base image
  # (which the first AlpaSim run builds). Always (re)built: Docker's layer
  # cache makes that instant unless alpasim_config/transfuser/ changed.
  if ! docker image inspect "${ALPASIM_BASE_IMAGE}" >/dev/null 2>&1; then
    echo "ERROR: ${ALPASIM_BASE_IMAGE} not built yet; run once with DRIVER=vavam first." >&2
    exit 1
  fi
  docker build --quiet -t "${ALPASIM_BASE_IMAGE/alpasim-base/alpasim-transfuser}" \
    --build-arg "BASE_TAG=${ALPASIM_BASE_IMAGE#*:}" "${ALPASIM_CONFIG_DIR}/transfuser"
fi

if [ ! -f "${VAVAM_CHECKPOINT}" ]; then
  echo "--- Downloading VaVAM-${VAVAM_MODEL} weights ---"
  bash "${ALPASIM_REPO}/data/download_vavam_assets.sh" --model "VaVAM-${VAVAM_MODEL}"
fi

rm -rf "${ALPASIM_SCENES_DIR}"
mkdir -p "${ALPASIM_SCENES_DIR}" "${ALPASIM_LOG_DIR}"
# A fixed-up copy with a map added (see stage_scene.py), which also sidesteps
# Stage 2's Docker run leaving the USDZ root-owned. ros2ncore's venv has numpy.
"${ROS2NCORE_VENV}/bin/python" "${ALPASIM_CONFIG_DIR}/stage_scene.py" "${LATEST_USDZ}" "${ALPASIM_SCENES_DIR}/scene.usdz"

# run_wizard <log dir> <project config> [extra Hydra overrides...]
# scenes.scene_ids=null: run every scene in local_usdz_dir (just ours) instead
# of the stock default, a Hugging Face clip. NGC_API_KEY (exported by
# reconstruct.sh) is passed through to the renderer; see project/common.yaml.
run_wizard() {
  local log_dir="$1" project="$2" status=0
  shift 2
  (cd "${ALPASIM_REPO}" && uv run --extra wizard alpasim_wizard \
    deploy=local \
    topology=1gpu \
    "${DRIVER_ARGS[@]}" \
    "hydra.searchpath=[file://${ALPASIM_CONFIG_DIR},file://${TRANSFUSER_PLUGIN_CONFIGS}]" \
    "+project=${project}" \
    "scenes.local_usdz_dir=${ALPASIM_SCENES_DIR}" \
    scenes.scene_ids=null \
    "wizard.log_dir=${log_dir}" \
    "$@") || status=$?
  # The wizard's "docker compose up" leaves the run's network and stopped
  # containers behind; after ~30 runs Docker runs out of network address pools.
  if [ -f "${log_dir}/docker-compose.yaml" ]; then
    docker compose -f "${log_dir}/docker-compose.yaml" down --remove-orphans >/dev/null 2>&1 || true
  fi
  return "${status}"
}

if [ "${ALPASIM_MODE}" = "novel" ]; then
  # Each viewpoint is its own run: AlpaSim can only override a recorded
  # camera's mounting, not add cameras, so one run can't render two of them.
  for offset in "${NOVEL_OFFSETS[@]}"; do
    IFS=, read -r dx dy dz <<< "${offset}"
    label=$(printf "x%+.1f_y%+.1f_z%+.1f" "${dx}" "${dy}" "${dz}")
    echo "--- Novel view ${label}: camera_front moved (${dx}, ${dy}, ${dz}) m ---"
    run_wizard "${ALPASIM_LOG_DIR}/${label}" replay \
      "$(python3 "${ALPASIM_CONFIG_DIR}/novel_view.py" "${ALPASIM_SCENES_DIR}/scene.usdz" camera_front "${dx}" "${dy}" "${dz}")"
  done
elif [ "${ALPASIM_MODE}" = "vavam" ]; then
  # "++": the wizard's config schema lacks this runtime setting, which the
  # runtime itself supports.
  # The 3 s force-GT warmup must also cover VaVAM's context (VAVAM_CONTEXT
  # frames at 2 Hz), or its first plan comes back empty and fails the rollout.
  # (TransFuser uses a single frame and keeps its plugin's 3 s.)
  warmup_args=()
  if [ "${DRIVER}" = "vavam" ]; then
    warmup_args=("runtime.simulation_config.force_gt_duration_us=$(( VAVAM_CONTEXT * 500000 > 3000000 ? VAVAM_CONTEXT * 500000 : 3000000 ))")
  fi
  run_wizard "${ALPASIM_LOG_DIR}" "${CLOSED_LOOP_PROJECT}" \
    "++runtime.simulation_config.start_time_offset_us=$(python3 -c "print(round(${VAVAM_START_S} * 1e6))")" \
    "${warmup_args[@]}"
elif [ "${ALPASIM_MODE}" = "openloop" ]; then
  run_wizard "${ALPASIM_LOG_DIR}" "${OPEN_LOOP_PROJECT}"
else
  run_wizard "${ALPASIM_LOG_DIR}" "${ALPASIM_MODE}"
fi

# Cut the plain rendered camera frames out of the rollout logs (AlpaSim's
# eval videos add the map and metrics, and only at the policy rate):
# <rollout dir>/rollout_asl_frames/<camera>.mp4. Runs in AlpaSim's base image,
# which has the tool's dependencies. Run as a module: the asl-to-frames script
# entry point names a main() the module doesn't define.
docker run --rm \
  --volume "${ALPASIM_LOG_DIR}:${ALPASIM_LOG_DIR}" \
  --volume "${ALPASIM_REPO}/src:/repo/src" \
  "${ALPASIM_BASE_IMAGE}" \
  uv run --no-sync python -m alpasim_utils.asl_to_frames "${ALPASIM_LOG_DIR}/**/rollouts/**/*.asl"

# Collect the videos in a directory we own: everything under rollouts/ was
# written by root (AlpaSim's containers), and snap-confined apps such as
# Firefox may only open files their user owns. Novel-view videos are named
# after their run's offset label, e.g. x+0.0_y+1.0_z+0.0_camera_front.mp4.
VIDEO_DIR="${ALPASIM_LOG_DIR}/videos"
mkdir -p "${VIDEO_DIR}"
find "${ALPASIM_LOG_DIR}" -path "*/rollouts/*_asl_frames/*.mp4" -print0 |
  while IFS= read -r -d '' video; do
    run_dir="${video%%/rollouts/*}"
    prefix=""
    [ "${run_dir}" != "${ALPASIM_LOG_DIR}" ] && prefix="$(basename "${run_dir}")_"
    cp "${video}" "${VIDEO_DIR}/${prefix}$(basename "${video}")"
  done
# With eval on, AlpaSim's own scored videos too (camera + bird's-eye map +
# metrics), as eval_<name>.mp4.
find "${ALPASIM_LOG_DIR}" -path "*/aggregate/videos/all/*.mp4" -print0 |
  while IFS= read -r -d '' video; do
    run_dir="${video%%/aggregate/*}"
    prefix=""
    [ "${run_dir}" != "${ALPASIM_LOG_DIR}" ] && prefix="$(basename "${run_dir}")_"
    cp "${video}" "${VIDEO_DIR}/${prefix}eval_$(basename "${video}")"
  done

if [ "${ALPASIM_MODE}" = "openloop" ]; then
  echo ""
  echo "--- Open-loop plans vs. the recording ---"
  docker run --rm \
    --volume "${ALPASIM_LOG_DIR}:${ALPASIM_LOG_DIR}" \
    --volume "${ALPASIM_SCENES_DIR}:${ALPASIM_SCENES_DIR}:ro" \
    --volume "${ALPASIM_CONFIG_DIR}:${ALPASIM_CONFIG_DIR}:ro" \
    --volume "${ALPASIM_REPO}/src:/repo/src" \
    "${ALPASIM_BASE_IMAGE}" \
    uv run --no-sync python "${ALPASIM_CONFIG_DIR}/openloop_report.py" \
      "${ALPASIM_LOG_DIR}" "${ALPASIM_SCENES_DIR}/scene.usdz" | tee "${ALPASIM_LOG_DIR}/openloop_report.txt"
fi

echo ""
echo "--- Rendered videos ---"
find "${VIDEO_DIR}" -name "*.mp4" | sort
echo "AlpaSim run logs and outputs are under ${ALPASIM_LOG_DIR}."
