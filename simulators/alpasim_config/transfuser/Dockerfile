# AlpaSim's base image plus its TransFuser driver plugin, which the stock image
# leaves out (it syncs only --extra all --extra recipes). The plugin source is
# already in the image under /repo/plugins; this just installs its extra.
# --inexact keeps the PyG wheels the base image installs outside the lockfile.
# Build: docker build -t alpasim-transfuser:<base tag> --build-arg BASE_TAG=<base tag> .
ARG BASE_TAG
FROM alpasim-base:${BASE_TAG}

WORKDIR /repo
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --inexact --extra all --extra recipes --extra transfuser

# Runtime fix for the plugin rejecting unknown GPUs (see the file).
COPY sitecustomize.py /tmp/sitecustomize.py
RUN cp /tmp/sitecustomize.py "$(/repo/.venv/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/"
