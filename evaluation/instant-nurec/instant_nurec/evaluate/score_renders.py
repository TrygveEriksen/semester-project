"""Score renders exported by another renderer (NuRec ``mode=val``) with the same GT and metrics.

NuRec must export full-resolution PNGs named by camera and frame END timestamp::

    mode=val dataset.n_val_image_subsample=1 test.save_results=true
    test.use_camera_name_dirs=true test.frame_naming=frame-end-timestamp

which gives ``<val dir>/pred_rgb/<camera_id>/<end timestamp us>.png``. Each render is
matched to its NCore frame by timestamp, cropped/resized exactly like Instant NuRec's
input (``--view``), and scored against the NCore image with the ego mask and the
dynamic-region mask of ``run_eval.py``. Depth is not scored: NuRec only exports a
colour-mapped distance image.
"""

from __future__ import annotations

import argparse
import logging
import math
import sys

from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from PIL import Image
from tqdm import tqdm

import ncore.data

from instant_nurec.datasets.instantnurec_base import CameraSubsampler
from instant_nurec.evaluate.ground_truth import SemanticSegmentationStore, camera_static_mask
from instant_nurec.evaluate.metrics import MetricAccumulator, psnr, ssim, without_border
from instant_nurec.evaluate.report import PAPER_REFERENCE, resize_image, save_comparison, write_results
from instant_nurec.ncore_input import resolve_ncore_paths
from instant_nurec.pretrained import MODEL_VARIANTS, get_model_profile
from instant_nurec.utils import ncore_utils


logger = logging.getLogger(__name__)


def _parse_frames(value: str) -> tuple[int, int]:
    start, step = (int(part) for part in value.split(":"))
    return start, step


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="score_renders.py", description=__doc__.split("\n\n")[0])
    parser.add_argument("--renders", type=Path, required=True, help="NuRec val directory containing pred_rgb/.")
    parser.add_argument("--ncore-path", type=Path, required=True, help="The sequence .json the renders belong to.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Results go to <output-dir>/<name>/.")
    parser.add_argument("--name", default=None, help="Result subdirectory (default: the renders' run id).")
    parser.add_argument(
        "--view",
        choices=[*MODEL_VARIANTS, "render"],
        default="pa-front",
        help="Crop/resize renders and GT like this Instant NuRec profile's input, or 'render' to keep NuRec's size.",
    )
    parser.add_argument("--camera-id", dest="camera_ids", action="append", default=None, help="Only these cameras.")
    parser.add_argument("--frames", type=_parse_frames, default=None, help="Only frames START:STEP (NCore indices).")
    parser.add_argument("--eval-size", default=None, help="WIDTHxHEIGHT to resize to after the view crop.")
    parser.add_argument("--include-ego", action="store_true", help="Also score pixels inside the static ego mask.")
    parser.add_argument("--save-images", type=int, default=8, help="Comparison PNGs per camera (0: none).")
    parser.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default="INFO")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = make_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eval_size = tuple(int(v) for v in args.eval_size.lower().split("x")) if args.eval_size else None

    rgb_root = args.renders / "pred_rgb"
    camera_dirs = sorted(p for p in rgb_root.iterdir() if p.is_dir()) if rgb_root.is_dir() else []
    if not camera_dirs:
        parser.error(f"no camera directories under {rgb_root}")
    if any(p.name.startswith("cam_") for p in camera_dirs):
        parser.error("renders use cam_XX directories; export with test.use_camera_name_dirs=true")

    (json_path,) = resolve_ncore_paths(args.ncore_path)
    _, _, dataset_paths = ncore_utils.parse_sequence_meta_file(json_path)
    sequence = ncore_utils.create_sequence_loader(
        dataset_paths=dataset_paths,
        open_consolidated=True,
        v4_poses_component_group="default",
        v4_intrinsics_component_group="default",
        v4_masks_component_group="default",
        v4_cuboids_component_group="default",
    )
    sseg = SemanticSegmentationStore.find(json_path)
    if sseg is None:
        logger.warning("No *.aux.sseg.zarr.itar next to %s; dynamic-region metrics are skipped", json_path)
    subsampler = None
    if args.view != "render":
        profile = get_model_profile(args.view)
        subsampler = CameraSubsampler(frame_width=profile.frame_width, frame_height=profile.frame_height)

    name = args.name or args.renders.resolve().parent.name
    out_dir = args.output_dir / name
    accumulator = MetricAccumulator()
    for camera_dir in camera_dirs:
        camera_id = camera_dir.name
        if args.camera_ids and camera_id not in args.camera_ids:
            continue
        sensor = sequence.get_camera_sensor(camera_id)
        end_us = sensor.get_frames_timestamps_us(ncore.data.FrameTimepoint.END).astype(np.int64)
        frame_of = {int(t): i for i, t in enumerate(end_us)}
        renders = sorted(camera_dir.glob("*.png"), key=lambda p: int(p.stem))
        if args.frames is not None:
            start, step = args.frames
            renders = [p for p in renders if frame_of[int(p.stem)] >= start and (frame_of[int(p.stem)] - start) % step == 0]
        static_mask = None if args.include_ego else camera_static_mask(sensor)
        save_every = max(1, math.ceil(len(renders) / args.save_images)) if args.save_images else 0

        for count, path in enumerate(tqdm(renders, desc=camera_id)):
            timestamp_us = int(path.stem)
            if timestamp_us not in frame_of:
                raise ValueError(f"{path}: no {camera_id} frame ends at {timestamp_us} us in {json_path}")
            frame_idx = frame_of[timestamp_us]
            pred = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
            gt = sensor.get_frame_image_array(frame_idx).astype(np.float32) / 255.0
            dynamic = sseg.dynamic_mask(camera_id, timestamp_us) if sseg is not None else None
            masks = {"static": static_mask, "dynamic": dynamic}
            if subsampler is not None:
                if pred.shape != gt.shape:
                    raise ValueError(
                        f"{path} is {pred.shape[1]}x{pred.shape[0]}, the camera {gt.shape[1]}x{gt.shape[0]}: "
                        "--view needs full-resolution renders (dataset.n_val_image_subsample=1), or use --view render"
                    )
                pred, gt = subsampler.apply_frame_data(pred), subsampler.apply_frame_data(gt)
                masks = {k: None if m is None else subsampler.apply_frame_data(m.astype(np.uint8)) > 0 for k, m in masks.items()}
            pred_t = torch.from_numpy(pred).to(device)
            gt_t = resize_image(torch.from_numpy(gt).to(device), (pred.shape[1], pred.shape[0]), "bilinear")
            masks_t = {
                k: None if m is None else resize_image(torch.from_numpy(m).to(device), (pred.shape[1], pred.shape[0]), "nearest")
                for k, m in masks.items()
            }
            pred_t = resize_image(pred_t, eval_size, "bilinear").clamp(0, 1)
            gt_t = resize_image(gt_t, eval_size, "bilinear")
            valid = torch.ones(gt_t.shape[:2], dtype=torch.bool, device=device)
            if masks_t["static"] is not None:
                valid &= ~resize_image(masks_t["static"], eval_size, "nearest")
            dyn = None
            if masks_t["dynamic"] is not None:
                dyn = resize_image(masks_t["dynamic"], eval_size, "nearest") & valid

            row = {
                "sequence_id": sequence.sequence_id,
                "clip": json_path.parent.name,
                "chunk": 0,
                "camera_id": camera_id,
                "frame_idx": frame_idx,
                "timestamp_us": timestamp_us,
                "split": "target",
                "psnr": psnr(pred_t, gt_t, valid),
                "ssim": ssim(pred_t, gt_t, without_border(valid)),
                "dynamic_fraction": math.nan if dyn is None else dyn.float().mean().item(),
            }
            if dyn is not None and dyn.any():
                row["dynamic_psnr"] = psnr(pred_t, gt_t, dyn)
                row["dynamic_ssim"] = ssim(pred_t, gt_t, dyn)
            accumulator.add(row)
            if save_every and count % save_every == 0:
                save_comparison(out_dir / "images" / camera_id / f"{frame_idx:05d}.png", pred_t, gt_t, dyn)

    summary = {
        "renders": str(args.renders.resolve()),
        "ncore_path": str(json_path),
        "view": args.view,
        "eval_size": list(eval_size) if eval_size else "view",
        "exclude_ego": not args.include_ego,
        "frames": list(args.frames) if args.frames else None,
        "cameras": sorted({row["camera_id"] for row in accumulator.rows}),
        "paper_reference": PAPER_REFERENCE["nurec"],
        "target": accumulator.summary("target"),
        "per_camera": {
            camera_id: MetricAccumulator([r for r in accumulator.rows if r["camera_id"] == camera_id]).summary("target")
            for camera_id in sorted({row["camera_id"] for row in accumulator.rows})
        },
    }
    write_results(out_dir, summary, accumulator.rows, PAPER_REFERENCE["nurec"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
