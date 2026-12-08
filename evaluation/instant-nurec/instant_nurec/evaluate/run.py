"""Reconstruct NCore clips with Instant NuRec and score held-out frames like the paper."""

from __future__ import annotations

import logging
import math
import random
import sys

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from torch.utils.data import DataLoader
from PIL import Image
from tqdm import tqdm
from upath import UPath

import instant_nurec.datasets  # noqa: F401  (populates dataset registry)
import instant_nurec.model as instantnurec_systems
import ncore.data

from ncore.impl.sensors.camera import CameraModel

from instant_nurec.config_schema.instantnurec import InstantNuRecConfig
from instant_nurec.datasets.instantnurec_ncore import NCoreInstantNuRecDataset, interval_list_intersect
from instant_nurec.evaluate.dynamic import enable_dynamic_layer
from instant_nurec.evaluate.ground_truth import (
    LidarDepthProjector,
    SemanticSegmentationStore,
    camera_static_mask,
    local_path,
)
from instant_nurec.evaluate.metrics import MetricAccumulator, depth_metrics, psnr, ssim, without_border
from instant_nurec.evaluate.protocols import (
    ProtocolName,
    StormWindow,
    StormWindowNCoreDataset,
    camera_time_span,
    chunk_target_indices,
    context_frame_indices,
    storm_target_indices,
)
from instant_nurec.evaluate.render import affine_row, render_rgb_and_distance
from instant_nurec.evaluate.report import PAPER_REFERENCE, resize_image, save_comparison, write_results
from instant_nurec.model.inference import KelvinInferenceModel
from instant_nurec.predict.render_video import _frame_context
from instant_nurec.primitives.kelvin_primitive import KelvinInstantNuRecPrimitive
from instant_nurec.utils.batch import CameraFreePoseViewGeometry, InstantNuRecDataBatch
from instant_nurec.utils.types import HalfClosedInterval, RigTrajectories


logger = logging.getLogger(__name__)

@dataclass
class EvalOptions:
    protocol: ProtocolName
    eval_size: tuple[int, int] | None  # (width, height); None keeps the render resolution
    depth_camera_ids: list[str]
    target_stride: int = 1
    target_frames: tuple[int, int] | None = None  # (start, step): only frames start::step, e.g. NuRec's hold-out
    max_windows: int | None = None
    max_depth_m: float | None = 80.0
    lidar_occlusion_filter: bool = True
    exclude_ego: bool = True
    isp_affine: bool = False
    keep_movable: bool = False
    dynamic_layer: bool = True
    lidar_id: str | None = None
    include_context: bool = False
    save_images: int = 0
    save_renders: bool = False  # write every scored target render (crop resolution) as a PNG
    storm_window: StormWindow = field(default_factory=StormWindow)


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _keep_movable_gaussians(model: KelvinInferenceModel) -> None:
    """Keep MOVABLE pixels in the static layer instead of dropping them.

    The released code has no dynamic layer: Gaussians classified as dynamic are
    removed, so moving (and, without cuboid tracks, all movable) objects vanish.
    """

    def no_dynamic_pixels(gs_xyz, semantic_argmax, *args, **kwargs):
        return torch.zeros_like(semantic_argmax[0], dtype=torch.bool)

    model._compute_dynamic_mask = no_dynamic_pixels  # type: ignore[method-assign]


def _context_time_span(dataset: NCoreInstantNuRecDataset, json_path: UPath) -> tuple[int, int]:
    """Mirror of the dataset's interval selection (rig poses intersected with context cameras)."""

    loaders = dataset._get_loaders_and_sensors(json_path, dataset.all_context_camera_ids)
    rig_timestamps = loaders.T_rig_worlds_with_timestamps_us[1]
    intervals = [HalfClosedInterval(int(rig_timestamps.min()), int(rig_timestamps.max()))]
    camera_timestamps = {}
    for camera_id in dataset.all_context_camera_ids:
        timestamps = loaders.camera_sensors[camera_id].get_frames_timestamps_us(ncore.data.FrameTimepoint.END)
        intervals = interval_list_intersect(
            intervals, HalfClosedInterval(int(timestamps.min()) - 100_000, int(timestamps.max()) + 100_000)
        )
        camera_timestamps[str(camera_id)] = timestamps
    return camera_time_span(camera_timestamps, intervals)


def _default_lidar(lidar_ids: list[str]) -> str | None:
    """The roof LiDAR when a rig has several (ours: lidar_top + lidar_side), else the only one."""

    top = [lidar_id for lidar_id in lidar_ids if "top" in lidar_id]
    return top[0] if top else (lidar_ids[0] if lidar_ids else None)


def _build_dataset(config: InstantNuRecConfig, options: EvalOptions) -> NCoreInstantNuRecDataset:
    dataset_config = config.dataset.predict
    assert dataset_config is not None
    kwargs = dict(
        frame_width=dataset_config.camera_subsampler.frame_width,
        frame_height=dataset_config.camera_subsampler.frame_height,
        n_frames_per_sample=dataset_config.frame_batch_sampler.n_frames_per_sample,
    )
    if options.protocol == "chunk":
        return NCoreInstantNuRecDataset(dataset_config, **kwargs)

    dataset = StormWindowNCoreDataset(dataset_config, window=options.storm_window, **kwargs)
    n_windows = max(
        options.storm_window.n_windows(*_context_time_span(dataset, path)) for path in dataset.ncore_json_paths
    )
    if options.max_windows is not None:
        n_windows = min(n_windows, options.max_windows)
    if n_windows == 0:
        raise ValueError(f"No clip is long enough for one {options.storm_window.window_us / 1e6:.1f} s window")
    dataset.num_samples_per_sequence = n_windows
    logger.info("STORM protocol: up to %d window(s) per sequence", n_windows)
    return dataset


def _full_camera_rig(
    dataset: NCoreInstantNuRecDataset, json_path: UPath, rig: RigTrajectories, camera_id: str
) -> RigTrajectories:
    # load_full_camera_rig refuses rigs whose chunks do not cover the whole clip (a
    # --render-video guard). Evaluation only renders frames inside reconstructed
    # chunks, so the guard is lifted here.
    saved = dataset.num_samples_per_sequence
    dataset.num_samples_per_sequence = sys.maxsize
    try:
        return dataset.load_full_camera_rig(json_path, rig, camera_id=camera_id)
    finally:
        dataset.num_samples_per_sequence = saved


@dataclass
class _ChunkCameraPlan:
    chunk_idx: int
    primitive: KelvinInstantNuRecPrimitive
    rig: RigTrajectories
    camera_id: str
    frames: dict[str, list[int]]  # split -> source frame indices


def _plan_sequence(
    dataset: NCoreInstantNuRecDataset,
    options: EvalOptions,
    primitives: list[KelvinInstantNuRecPrimitive],
    rigs: list[RigTrajectories],
    camera_sensors: dict[str, ncore.data.CameraSensorProtocol],
) -> list[_ChunkCameraPlan]:
    plans = []
    for chunk_idx, (primitive, rig) in enumerate(zip(primitives, rigs)):
        for camera_id in dataset.config.context_camera_ids:
            end_us = camera_sensors[camera_id].get_frames_timestamps_us(ncore.data.FrameTimepoint.END)
            context = context_frame_indices(rig, camera_id, end_us)
            if options.protocol == "storm":
                targets = storm_target_indices(options.storm_window, context, end_us)
            else:
                targets = chunk_target_indices(context, options.target_stride)
            if options.target_frames is not None:
                start, step = options.target_frames
                targets = [idx for idx in targets if idx >= start and (idx - start) % step == 0]
            frames = {"target": targets}
            if options.include_context:
                frames["context"] = context
            plans.append(_ChunkCameraPlan(chunk_idx, primitive, rig, camera_id, frames))
    return plans


def _evaluate_sequence(
    dataset: NCoreInstantNuRecDataset,
    options: EvalOptions,
    primitives: list[KelvinInstantNuRecPrimitive],
    out_batch: InstantNuRecDataBatch,
    accumulator: MetricAccumulator,
    image_dir: Path,
    device: torch.device,
) -> None:
    meta = out_batch.meta[0]
    json_path = UPath(str(meta["ncore_json_path"]))
    sequence_id = meta["sequence_id"]
    clip = local_path(json_path).parent.name  # sub-clips of one bag share the sequence id
    loaders = dataset._get_loaders_and_sensors(json_path, dataset.all_context_camera_ids)
    camera_sensors = {str(camera_id): sensor for camera_id, sensor in loaders.camera_sensors.items()}
    subsampler = dataset._build_camera_subsampler()

    sseg = SemanticSegmentationStore.find(json_path)
    if sseg is None:
        logger.warning("%s: no *.aux.sseg.zarr.itar next to the JSON; dynamic-region metrics are skipped", sequence_id)
    lidar = None
    if options.depth_camera_ids:
        try:
            lidar = LidarDepthProjector(
                loaders.sequence_loader,
                lidar_id=options.lidar_id or _default_lidar(loaders.sequence_loader.lidar_ids),
                max_depth_m=options.max_depth_m,
                occlusion_window=0.01 if options.lidar_occlusion_filter else 0.0,
                device=device,
            )
        except ValueError as exc:
            logger.warning("%s: %s; depth metrics are skipped", sequence_id, exc)

    plans = _plan_sequence(dataset, options, primitives, out_batch.context_rig, camera_sensors)
    n_targets = {camera_id: sum(len(p.frames["target"]) for p in plans if p.camera_id == camera_id) for camera_id in camera_sensors}
    saved_targets = {camera_id: 0 for camera_id in camera_sensors}

    for plan in plans:
        camera_sensor = camera_sensors[plan.camera_id]
        full_rig = _full_camera_rig(dataset, json_path, plan.rig, plan.camera_id)
        calibration = full_rig.camera_calibrations[plan.camera_id]
        geometry = CameraFreePoseViewGeometry.from_rig_trajectories(full_rig).to(device=device)
        frame_range = geometry.sensor_ids_to_frame_range[plan.camera_id]
        affine_index = affine_row(plan.rig, calibration.unique_sensor_idx) if options.isp_affine else None
        static_mask = camera_static_mask(camera_sensor) if options.exclude_ego else None
        if static_mask is not None:
            static_mask = torch.from_numpy(subsampler.apply_frame_data(static_mask.astype(np.uint8))).to(device) > 0
            static_mask = resize_image(static_mask, options.eval_size, "nearest")
        with_depth = lidar is not None and plan.camera_id in options.depth_camera_ids
        camera_model = (
            CameraModel.from_parameters(calibration.camera_model_parameters, device=device) if with_depth else None
        )
        save_every = max(1, math.ceil(n_targets[plan.camera_id] / options.save_images)) if options.save_images else 0

        for split, frame_indices in plan.frames.items():
            for frame_idx in tqdm(frame_indices, desc=f"{clip} chunk{plan.chunk_idx} {plan.camera_id} {split}"):
                context = _frame_context(
                    geometry,
                    unique_sensor_idx=calibration.unique_sensor_idx,
                    unique_frame_idx=frame_range[frame_idx],
                    device=device,
                )
                start_us = int(camera_sensor.get_frame_timestamp_us(frame_idx, ncore.data.FrameTimepoint.START))
                end_us = int(camera_sensor.get_frame_timestamp_us(frame_idx, ncore.data.FrameTimepoint.END))
                pred_rgb, _, pred_distance = render_rgb_and_distance(
                    plan.primitive,
                    context,
                    affine_index,
                    timestamp_us=(start_us + end_us) // 2 if options.dynamic_layer else None,
                )

                gt_rgb = camera_sensor.get_frame_image_array(frame_idx).astype(np.float32) / 255.0
                gt_rgb = torch.from_numpy(subsampler.apply_frame_data(gt_rgb)).to(device)
                dynamic = sseg.dynamic_mask(plan.camera_id, end_us) if sseg is not None else None
                if dynamic is not None:
                    dynamic = torch.from_numpy(subsampler.apply_frame_data(dynamic.astype(np.uint8))).to(device) > 0

                pred_rgb = resize_image(pred_rgb, options.eval_size, "bilinear").clamp(0.0, 1.0)
                gt_rgb = resize_image(gt_rgb, options.eval_size, "bilinear")
                if dynamic is not None:
                    dynamic = resize_image(dynamic, options.eval_size, "nearest")
                eval_height, eval_width = gt_rgb.shape[:2]
                valid = torch.ones(eval_height, eval_width, dtype=torch.bool, device=device)
                if static_mask is not None:
                    valid &= ~static_mask
                if dynamic is not None:
                    dynamic &= valid

                row = {
                    "sequence_id": sequence_id,
                    "clip": clip,
                    "chunk": plan.chunk_idx,
                    "camera_id": plan.camera_id,
                    "frame_idx": frame_idx,
                    "timestamp_us": end_us,
                    "split": split,
                    "psnr": psnr(pred_rgb, gt_rgb, valid),
                    "ssim": ssim(pred_rgb, gt_rgb, without_border(valid)),
                    "dynamic_fraction": math.nan if dynamic is None else dynamic.float().mean().item(),
                }
                if dynamic is not None and dynamic.any():
                    row["dynamic_psnr"] = psnr(pred_rgb, gt_rgb, dynamic)
                    row["dynamic_ssim"] = ssim(pred_rgb, gt_rgb, dynamic)

                if with_depth:
                    gt_range = lidar.range_image(camera_sensor, frame_idx, camera_model, eval_height, eval_width)
                    gt_range[~valid] = 0.0
                    depth = depth_metrics(
                        resize_image(pred_distance, options.eval_size, "nearest"),
                        gt_range,
                        dynamic,
                        max_depth=options.max_depth_m,
                    )
                    if depth is not None:
                        row.update(
                            abs_rel=depth.abs_rel,
                            delta1=depth.delta1,
                            dynamic_abs_rel=depth.dynamic_abs_rel,
                            dynamic_delta1=depth.dynamic_delta1,
                            static_abs_rel=depth.static_abs_rel,
                            static_delta1=depth.static_delta1,
                            metric_abs_rel=depth.metric_abs_rel,
                            depth_scale=depth.scale,
                            depth_pred_coverage=depth.pred_coverage,
                            n_lidar_pixels=depth.n_valid,
                        )
                accumulator.add(row)

                if split == "target" and options.save_renders:
                    path = image_dir / clip / "renders" / f"{plan.camera_id}_{frame_idx:05d}.png"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray((pred_rgb.clamp(0, 1) * 255).round().byte().cpu().numpy()).save(path)
                if split == "target" and save_every:
                    if saved_targets[plan.camera_id] % save_every == 0:
                        save_comparison(
                            image_dir / clip / f"{plan.camera_id}_{frame_idx:05d}.png",
                            pred_rgb,
                            gt_rgb,
                            dynamic,
                        )
                    saved_targets[plan.camera_id] += 1
        del geometry


def run_evaluation(config: InstantNuRecConfig, options: EvalOptions) -> dict:
    _seed_everything(config.seed)
    out_dir = Path(config.out_dir) / config.run_id
    logger.info("InstantNuRec EVAL run %s -> %s", config.run_id, out_dir)

    system = instantnurec_systems.make(config)
    device = torch.device("cuda")
    system.to(device).eval()
    if options.keep_movable:
        _keep_movable_gaussians(system.model)
    if options.dynamic_layer:
        enable_dynamic_layer(system.model)

    dataset = _build_dataset(config, options)
    # One loader batch = all chunks/windows of one sequence, so predict_step can merge them.
    loader = DataLoader(
        dataset,
        num_workers=config.system.predict_num_workers,
        batch_size=dataset.num_samples_per_sequence,
        collate_fn=InstantNuRecDataBatch.collate_fn,
    )
    accumulator = MetricAccumulator()
    with torch.inference_mode():
        for batch in loader:
            if len(batch) == 0:
                continue
            batch = batch.to(device)
            outputs = system.predict_step(batch)
            _evaluate_sequence(
                dataset,
                options,
                outputs["primitives"],
                outputs["batch"],
                accumulator,
                out_dir / "images",
                device,
            )
            del outputs, batch
            torch.cuda.empty_cache()

    splits = ["target"] + (["context"] if options.include_context else [])
    summary = {
        "run_id": config.run_id,
        "model": config.release_profile,
        "protocol": options.protocol,
        "eval_size": list(options.eval_size) if options.eval_size else "render",
        "context_camera_ids": list(config.dataset.predict.context_camera_ids),
        "depth_camera_ids": options.depth_camera_ids,
        "merge": config.predict.primitive_merge.enabled,
        "voxelization": config.predict.primitive_merge.enable_voxelization,
        "keep_movable": options.keep_movable,
        "dynamic_layer": options.dynamic_layer,
        "max_depth_m": options.max_depth_m,
        "lidar_occlusion_filter": options.lidar_occlusion_filter,
        "exclude_ego": options.exclude_ego,
        "isp_affine": options.isp_affine,
        "target_frames": list(options.target_frames) if options.target_frames else None,
        "lidar_id": options.lidar_id or "auto (top)",
        "clips": sorted({row["clip"] for row in accumulator.rows}),
        "paper_reference": PAPER_REFERENCE[options.protocol],
        **{split: accumulator.summary(split) for split in splits},
        **accumulator.per_clip_summaries("target"),
    }
    write_results(out_dir, summary, accumulator.rows, PAPER_REFERENCE[options.protocol])
    return summary
