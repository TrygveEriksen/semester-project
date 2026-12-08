# Paper-style evaluation

`run_eval.py` reconstructs NCore clips with Instant NuRec and scores **held-out frames** with
the metrics of the Instant NuRec paper (arXiv 2607.14203): PSNR and SSIM on the full image and
on the dynamic region, and LiDAR AbsRel and delta_1 after per-frame least-squares scale
alignment. `score_renders.py` scores renders from another renderer (NuRec `mode=val`) with the
same ground truth, masks, crop and metrics, so per-scene NuRec runs land in the same table.

## Setup

Rendering needs gsplat with compiled CUDA kernels. This machine has no CUDA toolkit, so the
kernels are built once inside the NuRec container:

```bash
../build_gsplat_kernels.sh
```

`uv sync` and plain `uv run` reinstall the JIT-only gsplat from `uv.lock`; rerun the script
afterwards (it reuses the wheel and takes seconds), and run the tests with
`uv run --no-sync --with scikit-image --with pytest python -m pytest tests/test_evaluate_metrics.py`.

## Protocols

| `--protocol` | paper | context | targets | resolution |
| --- | --- | --- | --- | --- |
| `storm` | Tab. 1 (Waymo, STORM protocol) | frames 0, 5, 10, 15 of each 2 s window of 20 frames at 10 Hz | the other 16 frames | 240x160 |
| `chunk` (default) | Tab. 2 / Fig. 7 (internal data) | the release profile's chunks (18 frames/camera, at most 0.75 s apart), merged with frustum ownership | every non-context frame inside the context span | the profile's input (784x448 for pa-front) |

The paper only spells out the `storm` protocol. `chunk` follows its description of the
rendering loss ("held-out views sampled uniformly within the context time window") and
uses the released model at its own operating point; `storm` runs the released 18-frame
checkpoints with 4 context frames, as the paper's Waymo evaluation did.
`--target-frames START:STEP` restricts the targets to a frame pattern, e.g. NuRec's hold-out.

## Metrics: what matches the paper and what does not

Matches the protocol the paper follows (STORM's `engine_storm.evaluate`):

* PSNR is computed per image and averaged over images; SSIM is
  `skimage.metrics.structural_similarity(data_range=1, channel_axis=-1)` (re-implemented in
  torch, tested to 1e-6 against skimage).
* The dynamic region is the movable-class pixels (person, rider, car, truck, bus, train,
  motorcycle, bicycle) of the NRE `*.aux.sseg.zarr.itar` store; dynamic PSNR/SSIM average only
  over frames with a non-empty mask.
* Depth: LiDAR projected into the first context camera (the paper's "front camera"), per-frame
  LS scale `s = sum(p g) / sum(p^2)`, AbsRel and delta_1 < 1.25; dynamic depth reuses the scale.

Differs, and why:

* **Dynamic layer rebuilt.** The released CLI exports a static PLY: it drops every Gaussian
  classified as dynamic and never runs the motion decoder, although the checkpoints contain it
  (`decoder.context_motion_head`). By default the evaluator runs the repository's full decoder
  (`KelvinDPTDecoder.decode`) to build the dynamic layer (keyframes at the neighbouring context
  frames; cuboid motion when the clip has tracks) and renders it at each frame's mid-exposure
  time with the paper's fade exp(-x^10), x = 1 at the outer keyframes (the paper does not give
  the normalisation). On NVIDIA's demo clip this lifts dynamic PSNR from 21.8 to 24.3 dB and
  AbsRel from 0.235 to 0.140. `--static-only` scores the released export (pq-front always is).
* **No learned sky head** in the released checkpoints (the sky cubemap is derived from observed pixels).
* **ISP affine off by default.** The paper applies the predicted per-camera affine before its
  photometric loss. With the released weights it lowers PSNR by about 3 dB even on context
  frames (demo clip: 24.1 vs 27.3 dB), so renders are scored in canonical colour;
  `--isp-affine` applies it as `render_preview` does.
* **Ego mask excluded.** NVIDIA's cameras see the hood (12.7% of the front camera on the demo
  clip, 8.9% on ours); Waymo's do not. Pixels in the camera's static NCore masks are excluded
  from every metric (`--include-ego` keeps them).
* **LiDAR occlusion filter.** The roof LiDAR sees past camera occluders (road under the hood,
  buildings through fences). A return projected within 1% of the image width of a return more
  than 10% closer is dropped (`--no-lidar-occlusion-filter`). The `*.aux.lidar-camvis` store does
  not help here: it only flags frustum membership.
* **LiDAR choice.** Rigs with several LiDARs use the one named `*top*` (`--lidar-id`).
* **Depth range.** LiDAR beyond `--max-depth-m` (80 m, about Waymo's range) is ignored and predictions
  are clamped to it (Eigen-style), so a sky-leak pixel cannot dominate the mean.

## Usage

```bash
python run_eval.py --model pa-front --ncore-path <clip>.json --output-dir <dir>      # chunk protocol
python run_eval.py --model pa-front --ncore-path <clip>.json --output-dir <dir> --protocol storm
python run_eval.py --model pa-front --camera-id camera_front --ncore-path <our clip>.json --output-dir <dir>
```

Results go to `<dir>/<run_id>/`: `summary.json` (means, counts and the paper's numbers),
`per_frame.csv` (every scored frame) and `images/` (render | GT | error | dynamic mask).
`--include-context` also scores the context frames as a sanity split.

## NuRec experiments on the same footing

`../calib-check/run_heldout.sh` trains NuRec with every 10th camera frame held out (NVIDIA's
NVS-benchmark recipe: `camera_frame_sampler=holdout` plus the matching `val_camera_frame_*`),
exports those frames at full resolution named by camera and END timestamp, and scores them with
`score_renders.py`, cropped like Instant NuRec's input:

```bash
INIT=instant EVAL_INSTANT=1 bash calib-check/run_heldout.sh <name>_instant <dataset dir>
INIT=lidar                  bash calib-check/run_heldout.sh <name>_lidar   <dataset dir>
```

LiDAR frames are not held out. NuRec refuses a `timestamp` LiDAR sampler next to a
non-`timestamp` camera sampler, so the LiDAR sampler becomes `holdout` with every frame included.

A `.lst` manifest of several clips is evaluated in one run; `summary.json` then also holds
`per_clip` and `mean_over_clips` (each clip counts once) next to the frame-weighted `target`.
`../calib-check/run_full_bag_eval.sh` prepares every 30 s sub-clip of the bag
(`reconstruct.sh prepare`), runs both NuRec experiments per clip and the feed-forward
evaluations over all clips, and writes `nurec-output/full_bag_eval/summary.md`.

NuRec's own `test/psnr` is not comparable: its default val split is every frame, all of them
also training frames, and it uses its own (dilated) masks.
