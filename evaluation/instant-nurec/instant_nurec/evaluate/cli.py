"""Argparse entry point for paper-style evaluation (``run_eval.py``)."""

from __future__ import annotations

import argparse
import logging
import sys

from pathlib import Path
from typing import Sequence

from instant_nurec.pretrained import DEFAULT_MODEL_VARIANT, MODEL_VARIANTS, get_model_profile


_PROTOCOL_EVAL_SIZE = {"storm": (240, 160), "chunk": None}


def _parse_size(value: str) -> tuple[int, int] | str:
    if value in ("render", "native"):
        return "render"
    try:
        width, height = (int(part) for part in value.lower().split("x"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected WIDTHxHEIGHT or 'render', got {value!r}") from exc
    return width, height


def _parse_frames(value: str) -> tuple[int, int]:
    try:
        start, step = (int(part) for part in value.split(":"))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected START:STEP, got {value!r}") from exc
    if step <= 0 or start < 0:
        raise argparse.ArgumentTypeError("START must be >= 0 and STEP > 0")
    return start, step


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_eval.py",
        description=(
            "Reconstruct NCore clips with Instant NuRec and report the paper's metrics "
            "(PSNR/SSIM, full image and dynamic region; LiDAR AbsRel/delta1) on held-out frames."
        ),
    )
    parser.add_argument("--model", choices=MODEL_VARIANTS, default=DEFAULT_MODEL_VARIANT)
    parser.add_argument("--ncore-path", type=Path, required=True, help="Sequence .json or .lst manifest.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Results go to <output-dir>/<run_id>/.")
    parser.add_argument(
        "--protocol",
        type=lambda value: "chunk" if value == "clip" else value,  # "clip": the protocol's former name
        choices=["chunk", "storm"],
        default="chunk",
        help=(
            "chunk: the release profile's chunks (18 frames/camera), merged, targets = all held-out "
            "frames in the context span (paper Tab. 2 / Fig. 7). storm: 2 s windows of 20 frames at "
            "10 Hz, context 0/5/10/15, the other 16 are targets, 240x160 (paper Tab. 1, Waymo)."
        ),
    )
    parser.add_argument(
        "--camera-id",
        dest="camera_ids",
        action="append",
        default=None,
        help="Context camera (repeat per camera). Targets are taken from the same cameras.",
    )
    parser.add_argument(
        "--depth-camera-id",
        dest="depth_camera_ids",
        action="append",
        default=None,
        help="Cameras that get LiDAR depth metrics (default: the first context camera, as in the paper).",
    )
    parser.add_argument(
        "--eval-size",
        type=_parse_size,
        default=None,
        help="WIDTHxHEIGHT to resize prediction and GT to before scoring, or 'render' (default: 240x160 for storm, render for clip).",
    )
    parser.add_argument("--no-merge", action="store_true", help="chunk protocol: score each chunk with its own Gaussians.")
    parser.add_argument(
        "--n-gaussians",
        type=int,
        default=0,
        help="Voxelize the merged scene to this many Gaussians, as run_inference --merge does (default 0: no voxelization).",
    )
    parser.add_argument("--max-chunks", type=int, default=8, help="chunk protocol: chunks per clip (13.5 s each).")
    parser.add_argument("--max-windows", type=int, default=None, help="storm protocol: windows per clip (default: all).")
    parser.add_argument("--target-stride", type=int, default=1, help="chunk protocol: score every Nth held-out frame.")
    parser.add_argument(
        "--target-frames",
        type=_parse_frames,
        default=None,
        help=(
            "Only score camera frames START, START+STEP, ... (NCore frame indices). Use the NuRec "
            "hold-out (dataset.val_camera_frame_start/step) to score the same frames as NuRec."
        ),
    )
    parser.add_argument("--max-depth-m", type=float, default=80.0, help="Ignore LiDAR returns beyond this range (<=0: keep all).")
    parser.add_argument(
        "--no-lidar-occlusion-filter",
        action="store_true",
        help="Keep LiDAR returns that project next to much closer returns (the roof LiDAR sees past camera occluders).",
    )
    parser.add_argument(
        "--include-ego",
        action="store_true",
        help="Score pixels inside the camera's static NCore masks (ego hood) too; excluded by default.",
    )
    parser.add_argument(
        "--isp-affine",
        action="store_true",
        help=(
            "Apply the predicted per-camera ISP affine before scoring, as render_preview does. Off by "
            "default: with the released weights it lowers PSNR by ~3 dB on context frames."
        ),
    )
    parser.add_argument(
        "--keep-movable",
        action="store_true",
        help=(
            "Keep MOVABLE Gaussians in the static layer. The released code drops them (it ships no "
            "dynamic layer), which removes every car when the clip has no cuboid tracks."
        ),
    )
    parser.add_argument(
        "--static-only",
        action="store_true",
        help=(
            "Score the released static export (movable Gaussians dropped). By default the dynamic layer is "
            "rebuilt from the released motion decoder (or cuboid tracks) and rendered at each frame's time, "
            "as in the paper's full model; pq-front is always static-only."
        ),
    )
    parser.add_argument("--lidar-id", default=None, help="LiDAR for depth GT (default: the one named *top*, else the first).")
    parser.add_argument("--include-context", action="store_true", help="Also score the context frames (sanity check).")
    parser.add_argument("--save-images", type=int, default=8, help="Comparison PNGs per camera and sequence (0: none).")
    parser.add_argument("--save-renders", action="store_true", help="Also save every scored target render as a PNG (images/<clip>/renders/).")
    parser.add_argument("--track-label-source", choices=["AUTOLABEL", "EXTERNAL", "GT_SYNTHETIC", "GT_ANNOTATION"], default="AUTOLABEL")
    parser.add_argument("--cuboid-padding", metavar=("X", "Y", "Z"), type=float, nargs=3, default=[1.0, 1.0, 1.0])
    parser.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"], default="INFO")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = make_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level.upper()))

    from instant_nurec.predict.render_preview import require_gsplat

    try:
        require_gsplat()
    except RuntimeError as exc:
        parser.error(str(exc))

    from instant_nurec.config_schema.dataset import (
        AdaptiveSequentialFrameBatchSamplerConfig,
        InstantNuRecSplitsConfig,
        NCoreInstantNuRecCuboidTracksParamsConfig,
        NCoreInstantNuRecDatasetConfig,
    )
    from instant_nurec.config_schema.instantnurec import GaussiansInstantNuRecSystemConfig, InstantNuRecConfig
    from instant_nurec.config_schema.models import (
        KelvinDPTDecoderConfig,
        KelvinModelConfig,
        KelvinPointQueryCADecoderConfig,
    )
    from instant_nurec.config_schema.predict import PredictConfig, PrimitiveMergeConfig
    from instant_nurec.evaluate.protocols import StormWindow
    from instant_nurec.evaluate.run import EvalOptions, run_evaluation
    from instant_nurec.ncore_input import resolve_ncore_paths

    profile = get_model_profile(args.model)
    camera_ids = list(args.camera_ids or profile.context_camera_ids)
    if len(camera_ids) not in profile.supported_camera_counts:
        parser.error(f"{args.model} expects {profile.supported_camera_counts} context camera(s); got {len(camera_ids)}")
    depth_camera_ids = list(args.depth_camera_ids or camera_ids[:1])
    if not set(depth_camera_ids) <= set(camera_ids):
        parser.error("--depth-camera-id must name context cameras")

    storm_window = StormWindow()
    if args.protocol == "storm":
        n_frames_per_sample = len(storm_window.context_offsets)
        merge = False
    else:
        n_frames_per_sample = profile.n_frames_per_sample
        merge = not args.no_merge
    if args.eval_size is None:
        eval_size = _PROTOCOL_EVAL_SIZE[args.protocol]
    else:
        eval_size = None if args.eval_size == "render" else args.eval_size

    decoder_config = (
        KelvinPointQueryCADecoderConfig(motion_depth=profile.motion_depth)
        if profile.decoder_kind == "point-query"
        else KelvinDPTDecoderConfig(motion_depth=profile.motion_depth)
    )
    config = InstantNuRecConfig(
        out_dir=str(args.output_dir),
        release_profile=args.model,
        system=GaussiansInstantNuRecSystemConfig(),
        model=KelvinModelConfig(decoder=decoder_config, track_padding_m=args.cuboid_padding),
        dataset=InstantNuRecSplitsConfig(
            predict=NCoreInstantNuRecDatasetConfig(
                ncore_json_paths=[str(p) for p in resolve_ncore_paths(args.ncore_path)],
                camera_subsampler={"frame_width": profile.frame_width, "frame_height": profile.frame_height},
                context_camera_ids=camera_ids,
                supervision_camera_ids=camera_ids,
                cuboid_tracks_params=NCoreInstantNuRecCuboidTracksParamsConfig(
                    track_label_source=args.track_label_source,
                ),
                frame_batch_sampler=AdaptiveSequentialFrameBatchSamplerConfig(
                    n_frames_per_sample=n_frames_per_sample,
                    n_samples_per_sequence=args.max_chunks,
                ),
            ),
        ),
        predict=PredictConfig(
            primitive_merge=PrimitiveMergeConfig(
                enabled=merge,
                enable_voxelization=merge and args.n_gaussians > 0,
                target_n_gaussians=max(args.n_gaussians, 1),
            ),
        ),
    )
    options = EvalOptions(
        protocol=args.protocol,
        eval_size=eval_size,
        depth_camera_ids=depth_camera_ids,
        target_stride=args.target_stride,
        target_frames=args.target_frames,
        max_windows=args.max_windows,
        max_depth_m=args.max_depth_m if args.max_depth_m > 0 else None,
        lidar_occlusion_filter=not args.no_lidar_occlusion_filter,
        exclude_ego=not args.include_ego,
        isp_affine=args.isp_affine,
        keep_movable=args.keep_movable,
        dynamic_layer=not args.static_only and profile.decoder_kind != "point-query",
        lidar_id=args.lidar_id,
        include_context=args.include_context,
        save_images=args.save_images,
        save_renders=args.save_renders,
        storm_window=storm_window,
    )
    run_evaluation(config, options)
    return 0


if __name__ == "__main__":
    sys.exit(main())
