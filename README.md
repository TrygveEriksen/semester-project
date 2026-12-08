# Reconstructing a real drive into a driveable simulation

Takes a ROS2 bag from NTNU NAPLab's data collection car, reconstructs the drive as 3D
Gaussians with NVIDIA NuRec, and loads the result back into CARLA or AlpaSim. This repo
holds the pipeline, the evaluation and the simulator adapters; the ROS2-to-NCore converter
is [a repo of its own](https://github.com/TrygveEriksen/ros2ncore).

Needs Linux, an NVIDIA GPU (an RTX 5090 here), Docker with the NVIDIA container toolkit,
conda, [uv](https://docs.astral.sh/uv/), and about 300 GB free for one bag's outputs.

## Where the pieces come from

Everything that reconstructs or renders is NVIDIA's, used stock. Nothing here vendors it,
so each piece has to be fetched:

| Piece | What it is | Where to get it |
|---|---|---|
| **ros2ncore** | stage 0, the ROS2 → NCore converter | [github.com/TrygveEriksen/ros2ncore](https://github.com/TrygveEriksen/ros2ncore), public. Commit `63710d4` for the reported results |
| **NCore** | the sequence format stage 0 writes | the `nvidia-ncore` wheel from `pypi.nvidia.com`, installed by ros2ncore's `requirements.txt`. Source: [github.com/NVIDIA/ncore](https://github.com/NVIDIA/ncore) |
| **Instant NuRec** | stage 1, feed-forward reconstruction | [github.com/NVIDIA/instant-nurec](https://github.com/NVIDIA/instant-nurec), public. Commit `9f2209e`. Paper: [arXiv:2607.14203](https://arxiv.org/abs/2607.14203) |
| **Instant NuRec weights** | `pa-front`, `pa-multiview` 1.1.0 | [huggingface.co/nvidia/instant-nurec](https://huggingface.co/nvidia/instant-nurec), downloaded on first use |
| **NuRec** | stages 0.5 and 2, training and aux labels | two NGC containers, not a source checkout: `nvcr.io/nvidia/nre/nre-ga:26.04` and `nvcr.io/nvidia/nre/nre-tools-ga:26.04`. [docs.nvidia.com/nurec](https://docs.nvidia.com/nurec/), source [github.com/NVIDIA/NuRec](https://github.com/NVIDIA/NuRec) |
| **CARLA** | stage 3 | [CARLA 0.9.16](https://github.com/carla-simulator/carla/releases), stock |
| **AlpaSim** | stage 3 | [github.com/NVlabs/alpasim](https://github.com/NVlabs/alpasim), stock |
| **The bag** | the input recording | NAPLab's, not redistributable. Ask the lab |

The NuRec containers are the one gated piece: they need an NGC account and API key
(step 5), and if the pull is refused you have to request access to the `nvidia/nre`
registry on NGC. Everything else above is a public clone, wheel or download.

## Setup

### 1. Pick a data root and clone this repo

`$WORK` is the data root: the bag, every output, and the third-party checkouts from the
steps below all live under it. This repo goes in `$WORK/code`.

```bash
export WORK=$HOME/semester-project
mkdir -p "$WORK"
git clone https://github.com/TrygveEriksen/semester-project.git "$WORK/code"
cd "$WORK/code"
```

Put the `export WORK=...` in your shell profile, or prefix every command with it. `$WORK`
defaults to `~/semester-project`, so with that layout you can leave it unset. The code and
the data are otherwise independent — the repo can sit anywhere as long as `$WORK` points at
the data root.

### 2. Create the conda environment

Python 3.11 exactly: the system Python is too new for `nvidia-ncore`'s torch dependency.
Everything else is built on top of this one.

```bash
conda create -y -n instant-nurec python=3.11
```

### 3. Clone ros2ncore

Stage 0: it converts the bag to an NCore v4 sequence and estimates the ego trajectory,
camera latency and mounting rotations the bag does not carry.

```bash
git clone https://github.com/TrygveEriksen/ros2ncore.git "$WORK/ros2ncore"
cd "$WORK/ros2ncore" && git checkout 63710d4   # the commit behind the reported results
```

`reconstruct.sh` builds its venv from the conda env's Python and installs its pinned
`requirements.txt` on the first run, so there is nothing to install by hand. `nvidia-ncore`
comes from NVIDIA's own index, so add `--extra-index-url https://pypi.nvidia.com` if pip
cannot find it.

### 4. Set up NVIDIA's instant-nurec with the evaluation code on top

```bash
git clone https://github.com/NVIDIA/instant-nurec.git "$WORK/instant-nurec"
cd "$WORK/instant-nurec" && git checkout 9f2209e
cp -r "$WORK"/code/evaluation/instant-nurec/{instant_nurec,tests,docs,run_eval.py,score_renders.py,requirements-test.txt} .
uv sync --extra render
```

Every file copied in is new, so NVIDIA's release stays unmodified. See
[`evaluation/instant-nurec/README.md`](evaluation/instant-nurec/README.md).

The weights come from [huggingface.co/nvidia/instant-nurec](https://huggingface.co/nvidia/instant-nurec)
and download themselves on first use. To avoid that, drop
`instant_nurec_pa_{front,multiview}_1.1.0.pth` into `$WORK/instant-nurec/checkpoints/pth/`
and the scripts use them instead.

### 5. Add your NGC API key and log in to nvcr.io

This is how you get NuRec. It ships as two containers rather than source, and the key is
what pulls them: `nre-ga:26.04` for stage 2 (training) and `nre-tools-ga:26.04` for stage
0.5 (auxiliary labels). `reconstruct.sh` reads the file and pulls them on its own.

Get the key from [ngc.nvidia.com](https://ngc.nvidia.com) — one line, no trailing newline.
If the pull is refused, your NGC account needs access to the `nvidia/nre` registry.

```bash
printf '%s' 'nvapi-...' > "$WORK/ngc_token.txt"
chmod 600 "$WORK/ngc_token.txt"
docker login nvcr.io -u '$oauthtoken' --password-stdin < "$WORK/ngc_token.txt"
```

The explicit `docker login` is needed because the next step pulls the NuRec image itself
without logging in first.

### 6. Build the gsplat CUDA kernels

The wheel ships none for a host without `nvcc`, and rendering fails without them. This
builds them inside the NuRec container and installs the wheel into the instant-nurec venv.

```bash
bash "$WORK/code/pipeline/build_gsplat_kernels.sh"
```

Rerun it after any `uv sync`, which puts the JIT-only gsplat back. It reuses the wheel, so
that takes seconds.

### 7. Put the bag in place

```bash
cp /path/to/LongPath8mpsFinal_0.mcap "$WORK/"
```

For a different bag, pass it as the second argument or set `MCAP_FILE`, and copy
`ros2ncore/config.example.yaml` to match its topics.

### 8. Only for stage 3: the simulators

Skip this if you only want reconstructions and scores.

**CARLA 0.9.16**, stock, unpacked at `$WORK/carla/CARLA_0.9.16` — the release tarball from
[the CARLA releases page](https://github.com/carla-simulator/carla/releases/tag/0.9.16).
It also needs the python3.10 venv its own `install_nurec.sh` sets up, at `$WORK/carla/venv`.
`simulators/nurec_viewer/replay.py` adapts CARLA's NuRec replay to the 26.04 server at run
time, and the gRPC stubs are generated on the first run.

**AlpaSim**, stock, plus the VaVAM weights under `data/drivers/vavam/`:

```bash
git clone https://github.com/NVlabs/alpasim.git "$WORK/alpasim"
```

### Check it

```bash
bash "$WORK/code/pipeline/reconstruct.sh" prepare
```

This runs stages 0 and 0.5 only — conversion, trajectory, camera timing, mounting
calibration and NVIDIA's auxiliary labels — and writes
`$WORK/ncore-input/LongPath8mpsFinal_0/`. If that appears, the setup works.

## Run

Reconstruct one 30 s clip, all the way to a trained scene:

```bash
CLIP_START_S=150 CLIP_DURATION_S=30 bash pipeline/reconstruct.sh all
```

Reconstruct, then view it in CARLA, or simulate it in AlpaSim:

```bash
bash pipeline/run_pipeline_carla.sh
```

```bash
ALPASIM_MODE=replay bash pipeline/run_pipeline_alpasim.sh
```

The full evaluation — eleven clips, both initialisations, four feed-forward
configurations, then the summary tables. About 20 GPU-hours, and resumable:

```bash
mkdir -p "$WORK/full_bag_logs"
nohup bash evaluation/run_full_bag_eval.sh > "$WORK/full_bag_logs/orchestrator.log" 2>&1 &
```

Stages 0–2 cache per bag and per clip, so a rerun only redoes what changed. `reconstruct.sh`
takes `all`, `prepare` or `view`, and reads `MCAP_FILE`, `CLIP_START_S`, `CLIP_DURATION_S`,
`NUREC_INIT`, `NUREC_SAMPLES`, `AUX_DATA` and more — see the header of the script.

## Other paths

Beyond `$WORK`, override any of these if your layout differs:

```bash
export INSTANT_NUREC_REPO="$WORK/instant-nurec"
export ROS2NCORE_REPO="$WORK/ros2ncore"
export CONDA_ROOT="$HOME/anaconda3"
export OUTPUT_DIR="$WORK/nurec-output"
```

## Layout

```
pipeline/      stages 0-2, the two stage-3 launchers, the gsplat kernel build
evaluation/    the held-out evaluation, summary tables and figure renders
simulators/    nurec_viewer/ (CARLA adapter), alpasim_config/ (Hydra overlays)
development/   the experiments behind the numbers quoted as measured during development
figures/       the pipeline diagram
```

`development/` and `evaluation/report_analysis/` keep their original hard-coded paths on
purpose: they are a record of what ran, not code to re-run. Each has a README saying so.

## Not included

The bag is NAPLab's to share, and the conversions, trained scenes and renders are several
hundred GB. NVIDIA's demo clip and anything derived from it is under NVIDIA's licence;
`evaluation/report_analysis/README.md` lists the recorded outputs left out for that reason.
CARLA, AlpaSim, NuRec and instant-nurec are all used stock and are not vendored here.
