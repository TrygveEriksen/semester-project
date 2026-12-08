#!/usr/bin/env bash
# Install gsplat with precompiled CUDA kernels into the instant-nurec venv.
#
# The instant-nurec `render` extra installs gsplat as sources that JIT-compile on first
# use, which needs a CUDA toolkit. This host has none (and its GCC 15 is too new for
# CUDA 12.8), so the kernels are built once inside the NuRec container (CUDA 12.8,
# GCC 13, matching the venv's torch 2.7+cu128) into a wheel kept under wheels/.
#
# `uv sync` / `uv run` reinstall the JIT-only gsplat from uv.lock; rerun this script
# afterwards (it reuses the wheel, so that takes seconds). For the tests use
# `uv run --no-sync ...`.
#
#   ./build_gsplat_kernels.sh            # build if needed, then install
#   TORCH_CUDA_ARCH_LIST="8.0;9.0" FORCE=1 ./build_gsplat_kernels.sh   # e.g. IDUN A100/H100
set -euo pipefail

WORK="${WORK:-${HOME}/semester-project}"      # data root: .cache/ and wheels/ live here
REPO="${INSTANT_NUREC_REPO:-${WORK}/instant-nurec}"
IMAGE="nvcr.io/nvidia/nre/nre-ga:26.04"
ARCH="${TORCH_CUDA_ARCH_LIST:-12.0}"          # RTX 5090
REV="$(grep -oP 'gsplat = \{ git = "[^"]+", rev = "\K[0-9a-f]+' "${REPO}/pyproject.toml")"
SRC="${WORK}/.cache/gsplat-src/${REV}"
WHEELS="${WORK}/wheels/gsplat-${REV:0:12}-sm${ARCH//[;.]/_}"
UV="${HOME}/.local/bin/uv"

if [ "${FORCE:-0}" = 1 ] || ! ls "${WHEELS}"/gsplat-*.whl >/dev/null 2>&1; then
  if [ ! -d "${SRC}" ]; then
    git clone -q https://github.com/nerfstudio-project/gsplat.git "${SRC}"
    git -C "${SRC}" checkout -q "${REV}"
    git -C "${SRC}" submodule update --init --recursive -q
  fi
  rm -rf "${WHEELS}" && mkdir -p "${WHEELS}"
  echo "Building gsplat ${REV:0:12} for sm ${ARCH} in ${IMAGE} ..."
  docker run --rm -u "$(id -u):$(id -g)" \
    -e HOME="${HOME}" -e CUDA_HOME=/usr/local/cuda -e TORCH_CUDA_ARCH_LIST="${ARCH}" -e MAX_JOBS=8 \
    -e PATH=/usr/local/cuda/bin:/usr/bin:/bin \
    -v "${HOME}:${HOME}" -w "${REPO}" --entrypoint bash "${IMAGE}" -c \
    "${UV} build --wheel --no-build-isolation --python ${REPO}/.venv/bin/python --out-dir ${WHEELS} ${SRC}"
fi

"${UV}" pip install --python "${REPO}/.venv/bin/python" --reinstall --no-deps "${WHEELS}"/gsplat-*.whl
"${REPO}/.venv/bin/python" -c "from gsplat.cuda._backend import _C; assert _C is not None; print('gsplat CUDA kernels OK')"
