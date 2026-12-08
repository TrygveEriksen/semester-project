#!/usr/bin/env bash
set -euo pipefail

# Usage: ./run_pipeline_carla.sh [all|view] [path/to/bag.mcap]
#   all  (default) — convert the .mcap to NCore (ros2ncore), generate NVIDIA aux data
#                    (nre-tools), initialise the Gaussians (NUREC_INIT=lidar by
#                    default; =instant runs Instant NuRec feed-forward instead),
#                    then NuRec training, then view the result in CARLA.
#   view           — skip straight to Stage 3, viewing the newest existing last.usdz
#                    under nurec-output/. Useful for iterating on the CARLA/viewer
#                    side without re-running the slow initialisation + training stages.
# Stages 0-2 live in reconstruct.sh (shared with run_pipeline_alpasim.sh); see it
# for the environment variables they take (MCAP_FILE, CLIP_*, NUREC_SAMPLES,
# AUX_DATA/FORCE_AUX for the NVIDIA aux-data step, CONFIG_NAME, ...).
source "$(dirname "$(realpath "$0")")/reconstruct.sh" "$@"

# --- Stage 3 (view the trained scenario live, inside CARLA's own NuRec replay) ---
CARLA_ROOT="${CARLA_ROOT:-${WORK}/carla/CARLA_0.9.16}"
export CARLA_ROOT                            # stock CARLA, never modified; see nurec_viewer/replay.py
NUREC_VIEWER_DIR="${CODE}/simulators/nurec_viewer"   # project-side launcher + generated gRPC stubs
NUREC_VENV="${NUREC_VENV:-${WORK}/carla/venv}"       # python3.10 venv, set up to match install_nurec.sh
# Pointed at nre-ga:26.04 instead of CARLA's bundled
# docker.io/carlasimulator/nvidia-nurec-grpc:0.2.0 (NuRec v25.7.9): that older
# server doesn't recognize the 'free-pose-calib' calibration model used by
# car2sim_6cam.yaml, and no newer nurec-grpc tag exists on Docker Hub nor an
# older nre-ga tag on NGC to meet it halfway. nurec_viewer/replay.py adapts
# CARLA's stock render service to this image at runtime.
export NUREC_IMAGE="${NRE_TRAIN_IMAGE}"
VIEW_OUTPUT_DIR="${VIEW_OUTPUT_DIR:-${WORK}/nurec-view-output}"
# Optional CARLA render quality (e.g. CARLA_QUALITY=Low). Unset = CARLA's
# default (Epic). Low hung generate_opendrive_world() in one run, so it is
# opt-in only.
CARLA_QUALITY="${CARLA_QUALITY:-}"
CARLA_ARGS=()
if [ -n "${CARLA_QUALITY}" ]; then
  CARLA_ARGS+=(-quality-level="${CARLA_QUALITY}")
fi
# Extra CarlaUE4 flags, e.g. CARLA_EXTRA_ARGS="-RenderOffScreen" (no CARLA
# window; the NuRec pygame window, including the overhead view, still shows).
read -r -a _carla_extra <<< "${CARLA_EXTRA_ARGS:-}"
CARLA_ARGS+=("${_carla_extra[@]}")
# Optional: cap NuRec camera rate (stock example renders 3 cameras at 30 fps),
# e.g. NUREC_CAMERA_FPS=10 ./run_pipeline_carla.sh view
export NUREC_CAMERA_FPS="${NUREC_CAMERA_FPS:-}"
### ---------------------------------------------------------------------------

echo "=== Stage 3: viewing ${LATEST_USDZ} live in CARLA (NuRec replay) ==="

if ! docker info >/dev/null 2>&1; then
  echo "ERROR: current shell can't talk to the Docker daemon." >&2
  echo "If you just ran 'sudo usermod -aG docker \$USER', you need a fresh" >&2
  echo "login session (log out/in, or at least a new terminal) for that to" >&2
  echo "take effect before re-running this script." >&2
  exit 1
fi

# UE4 needs a real X11 display. A plain login shell (e.g. after 'su - $USER'
# to refresh docker group membership) doesn't inherit the desktop session's
# DISPLAY/XAUTHORITY, so set them explicitly rather than relying on the
# environment this script happens to be run from.
export DISPLAY="${DISPLAY:-:0}"
# On a Wayland desktop, Xwayland's auth file is /run/user/<uid>/.mutter-Xwaylandauth.*
# (random suffix per login), not ~/.Xauthority, so fall back to the newest one.
if [ -z "${XAUTHORITY:-}" ] || [ ! -r "${XAUTHORITY}" ]; then
  XAUTHORITY=$(ls -t "/run/user/$(id -u)"/.mutter-Xwaylandauth.* 2>/dev/null | head -n 1 || true)
  XAUTHORITY="${XAUTHORITY:-$HOME/.Xauthority}"
fi
export XAUTHORITY
echo "Using DISPLAY=${DISPLAY} XAUTHORITY=${XAUTHORITY}"

# A previous run that crashed or timed out (e.g. mid-world-generation) can
# leave CarlaUE4 still holding port 2000, which fails the next launch with
# "bind: Address already in use" — so clear any stale instance first.
pkill -9 -f CarlaUE4-Linux-Shipping 2>/dev/null || true
sleep 1

# Launch CARLA's own Unreal server (windowed — this machine has a real
# desktop session) and wait for it to accept client connections.
"${CARLA_ROOT}/CarlaUE4.sh" "${CARLA_ARGS[@]}" &
CARLA_PID=$!

cleanup_carla() {
  # CARLA_PID is the CarlaUE4.sh launcher; the UE4 server is its child and
  # would otherwise keep running (and rendering) after this script exits.
  pkill -9 -P "${CARLA_PID}" 2>/dev/null || true
  kill -9 "${CARLA_PID}" 2>/dev/null || true
}
trap cleanup_carla EXIT

echo "Waiting for CARLA server on port 2000..."
CARLA_READY=0
for _ in $(seq 1 60); do
  if (exec 3<>/dev/tcp/127.0.0.1/2000) 2>/dev/null; then
    CARLA_READY=1
    break
  fi
  if ! kill -0 "${CARLA_PID}" 2>/dev/null; then
    echo "ERROR: CarlaUE4 exited before opening port 2000 (check DISPLAY=${DISPLAY} / XAUTHORITY=${XAUTHORITY})." >&2
    exit 1
  fi
  sleep 1
done
if [ "${CARLA_READY}" -ne 1 ]; then
  echo "ERROR: CARLA server did not open port 2000 within 60s." >&2
  exit 1
fi

if [ ! -d "${NUREC_VIEWER_DIR}/_generated/nre/grpc/protos" ]; then
  echo "--- Generating NuRec gRPC stubs into ${NUREC_VIEWER_DIR}/_generated ---"
  "${NUREC_VENV}/bin/python" "${NUREC_VIEWER_DIR}/build_protos.py" "${CARLA_ROOT}"
fi

mkdir -p "${VIEW_OUTPUT_DIR}"
"${NUREC_VENV}/bin/python" "${NUREC_VIEWER_DIR}/replay.py" \
  --usdz-filename "${LATEST_USDZ}" \
  --move-spectator \
  --saveimages \
  --output-dir "${VIEW_OUTPUT_DIR}"

echo "Replay window closed. Saved frames (if any) are under ${VIEW_OUTPUT_DIR}."
