# Reconstructing a real drive into a driveable simulation

Code for a project that takes a ROS2 bag from NTNU NAPLab's data collection car,
reconstructs the drive as 3D Gaussians with NVIDIA NuRec and Instant NuRec, and puts the
result back into a simulator (CARLA and AlpaSim) so a driving policy can be run through it.

The reconstruction stages, the evaluation and the simulator adapters are here. The
ROS2-to-NCore converter is a repo of its own:
[github.com/TrygveEriksen/ros2ncore](https://github.com/TrygveEriksen/ros2ncore).

## The pipeline

| Stage | What happens | Code |
|---|---|---|
| 0 | ROS2 bag → NCore v4 sequence, with the ego trajectory, camera latency and mounting rotations worked out | `ros2ncore` (separate repo) |
| 0.5 | NVIDIA's auxiliary data (segmentation, tracks) via the `nre-tools` container | `pipeline/reconstruct.sh` |
| 1 | Instant NuRec feed-forward pass, used as optional initialisation | `pipeline/reconstruct.sh` |
| 2 | NuRec training (60k samples, `3dgut_static_calib`), LiDAR-initialised by default | `pipeline/reconstruct.sh` |
| 3 | Replay or drive the scene in CARLA or AlpaSim | `pipeline/run_pipeline_{carla,alpasim}.sh`, `simulators/` |
| — | Scoring on frames the reconstruction never trained on | `evaluation/` |

`pipeline/reconstruct.sh` runs stages 0–2 and is what the two stage-3 scripts source. It
caches per-bag and per-clip work, so a rerun only redoes what changed.

## Layout

```
pipeline/      stages 0-2, the two stage-3 launchers, and the gsplat kernel build
evaluation/    the paper-style evaluation: drivers, the summary tables, the figure renders
  instant-nurec/   additions to NVIDIA's instant-nurec release (upstream untouched)
  report_analysis/ one-off analyses behind the rig, route and codec numbers, with outputs
simulators/    nurec_viewer/ (CARLA run-time adapter), alpasim_config/ (Hydra overlays)
development/   the experiments behind the numbers quoted as measured during development
figures/       the pipeline diagram
```

## Setup

Nothing in this repo is installable on its own — it drives other people's code. What has
to exist first:

| | |
|---|---|
| **The bag** | `LongPath8mpsFinal_0.mcap`, NAPLab's. Not distributable. |
| **ros2ncore** | cloned next to the data root, with the venv `reconstruct.sh` builds for it |
| **NVIDIA instant-nurec** | release `9f2209e`, plus `evaluation/instant-nurec/` dropped on top (see its README) |
| **NuRec** | the `nvcr.io/nvidia/nre/nre-ga:26.04` container, and an NGC API key in `$WORK/ngc_token.txt` |
| **CARLA 0.9.16** | stock, for stage 3; `simulators/nurec_viewer/replay.py` adapts it at run time |
| **AlpaSim** | stock checkout of NVlabs/alpasim, for stage 3 |
| **A GPU** | an RTX 5090 here. Stage 0.5 needs one even for `--help`. |

Versions, as used for the reported results: Python 3.11.17, torch 2.7.0+cu128,
gsplat 1.5.3, nvidia-ncore 19.8.0, rosbags 0.11.7, kiss-icp 1.3.0,
opencv-python-headless 5.0.0.93, av 18.1.0.

### Paths

The code and the data are separate. Every script takes the data root from `$WORK`
(default `~/movefromidun`) and finds its sibling scripts relative to itself, so the repo
can sit anywhere:

```bash
export WORK=/path/to/data-root          # the bag, ncore-input/, nurec-output/, caches
export INSTANT_NUREC_REPO="$WORK/instant-nurec"   # if it is somewhere else
export ROS2NCORE_REPO="$WORK/ros2ncore"
export CONDA_ROOT="$HOME/anaconda3"
```

`development/` and `evaluation/report_analysis/` are the two exceptions: they are kept
exactly as they ran, hard-coded paths included, because they are a record rather than
something to re-run. Each has a README saying so.

## Running it

One 30 s clip, all the way through to a trained scene:

```bash
bash pipeline/reconstruct.sh all
```

```bash
CLIP_START_S=150 CLIP_DURATION_S=30 bash pipeline/reconstruct.sh all
```

Stage 3, which reruns stages 0–2 first (cached, so usually a no-op):

```bash
bash pipeline/run_pipeline_carla.sh
```

```bash
ALPASIM_MODE=replay bash pipeline/run_pipeline_alpasim.sh
```

The full evaluation — eleven 30 s clips, both initialisations, four feed-forward
configurations, then the summary tables. This is about 20 GPU-hours:

```bash
mkdir -p "$WORK/full_bag_logs" && nohup bash evaluation/run_full_bag_eval.sh > "$WORK/full_bag_logs/orchestrator.log" 2>&1 &
```

It is resumable: finished clips and runs are skipped on a rerun.

## What is not here

The bag, the NCore conversions, the trained scenes and the renders — several hundred GB,
and the bag is NAPLab's to share. NVIDIA's demo clip and anything derived from it is under
NVIDIA's licence; `evaluation/report_analysis/README.md` lists the few recorded outputs
left out for that reason. CARLA, AlpaSim, NuRec and instant-nurec are all used stock and
are not vendored here.
