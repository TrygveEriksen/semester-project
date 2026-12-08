#!/usr/bin/env python3
"""Tiles for the render-comparison figures of Experiments 1 and 2.

For each frame in figure_frames.json (chosen by select_figure_frames.py): the ground truth,
the Instant NuRec render (figure_renders/, re-rendered by run_eval.py --save-renders), the NuRec
renders of both initialisations (held-out val export), and their error maps, all cropped like
Instant NuRec's input. Error = mean absolute RGB error, inferno colour map over 0..0.25; the ego
hood (excluded from every metric) is grey. PSNR per tile comes from the evaluation's CSVs.
Writes $FIGURES_DIR (default ~/project_report/figures/renders)/*.jpg and tiles.json.
"""

from __future__ import annotations

import json
import os
import sys

from pathlib import Path

import numpy as np
import pandas as pd

from PIL import Image

WORK_DEFAULT = Path(os.environ.get("WORK", Path.home() / "semester-project"))
sys.path.insert(0, os.environ.get("INSTANT_NUREC_REPO", str(WORK_DEFAULT / "instant-nurec")))

import ncore.data  # noqa: E402

from upath import UPath  # noqa: E402

from instant_nurec.datasets.instantnurec_base import CameraSubsampler  # noqa: E402
from instant_nurec.evaluate.ground_truth import camera_static_mask  # noqa: E402
from instant_nurec.pretrained import get_model_profile  # noqa: E402
from instant_nurec.utils import ncore_utils  # noqa: E402


WORK = WORK_DEFAULT
OUT = Path(os.environ.get("OUTPUT_DIR", WORK / "nurec-output"))
FIG = Path(os.environ.get("FIGURES_DIR", Path.home() / "project_report" / "figures" / "renders"))
LUT = np.load(Path(__file__).with_name("inferno_lut.npy"))  # matplotlib inferno, 256 x RGB
ERROR_MAX = 0.25
TILE_WIDTH = 640


def nurec_run(dataset: str, clip: str, init: str) -> str:
    if dataset == "NVIDIA":
        return f"nvidia_demo_{init}"
    start = int(clip.split("_")[-1].split("s")[0])
    return f"longpath30_{init}" if start == 0 else f"longpath_{start}s_{init}"


def csv_psnr(path: Path, clip: str, camera: str, frame: int) -> float:
    df = pd.read_csv(path)
    row = df[(df["clip"].astype(str) == clip) & (df["camera_id"] == camera) & (df["frame_idx"] == frame) & (df["split"] == "target")]
    return float(row["psnr"].iloc[0])


def save(image: np.ndarray, name: str) -> None:
    pixels = (np.clip(image, 0, 1) * 255).round().astype(np.uint8)
    tile = Image.fromarray(pixels)
    tile = tile.resize((TILE_WIDTH, round(TILE_WIDTH * tile.height / tile.width)), Image.LANCZOS)
    tile.save(FIG / f"{name}.jpg", quality=90)


def error_map(pred: np.ndarray, gt: np.ndarray, ego: np.ndarray | None) -> np.ndarray:
    error = np.abs(pred - gt).mean(-1) / ERROR_MAX
    colored = LUT[(np.clip(error, 0, 1) * 255).round().astype(int)]
    if ego is not None:
        colored[ego] = 0.5
    return colored


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    profile = get_model_profile("pa-front")
    sub = CameraSubsampler(frame_width=profile.frame_width, frame_height=profile.frame_height)
    tiles = {}
    for frame in json.loads((OUT / "full_bag_eval" / "figure_frames.json").read_text()):
        dataset, clip, camera, idx = frame["dataset"], frame["clip"], frame["camera"], frame["frame_idx"]
        key = f"{dataset.lower()}_{frame['scenario']}"
        _, _, paths = ncore_utils.parse_sequence_meta_file(UPath(frame["json"]))
        seq = ncore_utils.create_sequence_loader(dataset_paths=paths, open_consolidated=True,
                                                 v4_poses_component_group="default", v4_intrinsics_component_group="default",
                                                 v4_masks_component_group="default", v4_cuboids_component_group="default")
        sensor = seq.get_camera_sensor(camera)
        end_us = int(sensor.get_frame_timestamp_us(idx, ncore.data.FrameTimepoint.END))
        gt = sub.apply_frame_data(sensor.get_frame_image_array(idx).astype(np.float32) / 255.0)
        mask = camera_static_mask(sensor)
        ego = None if mask is None else sub.apply_frame_data(mask.astype(np.uint8)) > 0
        save(gt, f"{key}_gt")
        entry = {"frame": frame}

        ff_dir = OUT / "full_bag_eval" / "figure_renders" / key
        ff = np.asarray(Image.open(ff_dir / "images" / clip / "renders" / f"{camera}_{idx:05d}.png"), dtype=np.float32) / 255.0
        save(ff, f"{key}_ff")
        save(error_map(ff, gt, ego), f"{key}_ff_err")
        entry["ff_psnr"] = csv_psnr(ff_dir / "per_frame.csv", clip, camera, idx)

        for init in ("instant", "lidar"):
            run = OUT / f"heldout_{nurec_run(dataset, clip, init)}"
            (png,) = list((run / "val").glob(f"*/val/pred_rgb/{camera}/{end_us}.png"))
            pred = sub.apply_frame_data(np.asarray(Image.open(png).convert("RGB"), dtype=np.float32) / 255.0)
            save(pred, f"{key}_nurec_{init}")
            save(error_map(pred, gt, ego), f"{key}_nurec_{init}_err")
            entry[f"nurec_{init}_psnr"] = csv_psnr(run / "eval" / "pa-front" / "per_frame.csv", clip, camera, idx)
        tiles[key] = entry
        print(key, {k: round(v, 2) for k, v in entry.items() if k.endswith("psnr")})
    (FIG / "tiles.json").write_text(json.dumps(tiles, indent=2))


if __name__ == "__main__":
    main()
