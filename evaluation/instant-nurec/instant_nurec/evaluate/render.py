"""Render a calibrated camera frame with colour and along-ray depth."""

from __future__ import annotations

import torch

from instant_nurec.evaluate.dynamic import gaussians_at
from instant_nurec.predict.render_preview import (
    _ftheta_gsplat_parameters,
    _looks_like_ftheta,
    composite_sky_and_affine,
    require_gsplat,
)
from instant_nurec.primitives.kelvin_primitive import KelvinInstantNuRecPrimitive
from instant_nurec.utils.batch import DataAndRenderingBatch
from instant_nurec.utils.cubemap import sample_sky_cubemap
from instant_nurec.utils.geometry import tquat_to_se3_matrix
from instant_nurec.utils.misc import unpack_optional
from instant_nurec.utils.types import RigTrajectories


def affine_row(context_rig: RigTrajectories, unique_sensor_idx: int) -> int:
    """Row of ``primitive.affine_matrix`` for a camera (rows follow the context rig's calibrations)."""

    sensor_indices = [calibration.unique_sensor_idx for calibration in context_rig.camera_calibrations.values()]
    return sensor_indices.index(unique_sensor_idx)


@torch.inference_mode()
def render_rgb_and_distance(
    primitive: KelvinInstantNuRecPrimitive,
    context: DataAndRenderingBatch,
    affine_index: int | None,
    frame_index: int = 0,
    timestamp_us: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Same image as ``render_preview.render_composited_frame`` plus expected hit distance.

    ``affine_index`` selects the predicted per-camera ISP affine; None renders the
    canonical colours (identity affine). ``timestamp_us`` adds the dynamic layer as it is
    at that time (see ``evaluate.dynamic``); None renders the static layer only. Returns the composited RGB (H, W, 3), the
    Gaussian opacity (H, W) and the opacity-normalised along-ray distance (H, W)
    from gsplat's ``RGB-Ed`` mode.
    """

    rendering = unpack_optional(unpack_optional(context.rendering).camera)
    device = primitive.device()
    world_rays = rendering.rays[frame_index].to(device=device, dtype=torch.float32).contiguous()
    height, width = world_rays.shape[:2]
    sensor_parameters = rendering.sensor_model_parameters[frame_index]
    if not _looks_like_ftheta(sensor_parameters):
        raise NotImplementedError(
            f"Calibrated rendering supports NCore F-theta cameras only; got {type(sensor_parameters).__name__}."
        )

    rasterization = require_gsplat()
    ftheta_coeffs, rolling_shutter, global_shutter = _ftheta_gsplat_parameters(sensor_parameters)
    focal = float(sensor_parameters.angle_to_pixeldist_poly[1])
    cx, cy = (float(value) for value in sensor_parameters.principal_point)
    intrinsics = torch.tensor([[focal, 0.0, cx], [0.0, focal, cy], [0.0, 0.0, 1.0]], device=device)
    camera_to_world_start = tquat_to_se3_matrix(rendering.poses_tquat_startend[frame_index, 0], unbatch=True)
    camera_to_world_end = tquat_to_se3_matrix(rendering.poses_tquat_startend[frame_index, 1], unbatch=True)
    world_to_camera = torch.linalg.inv(camera_to_world_start.to(device=device, dtype=torch.float32))
    world_to_camera_end = torch.linalg.inv(camera_to_world_end.to(device=device, dtype=torch.float32))

    rendered, rendered_alpha, _ = rasterization(
        **gaussians_at(primitive, timestamp_us),
        viewmats=world_to_camera.unsqueeze(0),
        Ks=intrinsics.unsqueeze(0),
        width=width,
        height=height,
        near_plane=0.2,
        far_plane=torch.finfo(torch.float32).max,
        sh_degree=None,
        render_mode="RGB-Ed",
        camera_model="ftheta",
        packed=False,
        with_ut=True,
        with_eval3d=True,
        global_z_order=False,
        rays=world_rays.unsqueeze(0),
        ftheta_coeffs=ftheta_coeffs,
        rolling_shutter=rolling_shutter,
        viewmats_rs=(world_to_camera_end.unsqueeze(0) if rolling_shutter != global_shutter else None),
    )
    opacity = rendered_alpha[0, ..., 0]
    sky = sample_sky_cubemap(primitive.sky_cubemap, world_rays[..., 3:])
    if affine_index is None:
        affine = torch.eye(3, 4, device=device)
    else:
        affine = primitive.affine_matrix[affine_index].float()
    composed = composite_sky_and_affine(rendered[0, ..., :3], opacity, sky, affine)
    return composed, opacity, rendered[0, ..., 3]
