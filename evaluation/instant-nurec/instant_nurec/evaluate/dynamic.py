"""Dynamic layer for evaluation, rebuilt from parts the release ships but does not wire up.

The released inference path (``KelvinStaticCore``) exports a static PLY: it runs only the
static heads and drops every Gaussian classified as dynamic. The checkpoints nevertheless
contain the trained motion decoder (``decoder.context_motion_head``), and the repository's
full decoder (``KelvinDPTDecoder.decode``) turns its output into a ``KelvinDynamicLayer``:
movable pixels become Gaussians with three keyframes (mu + d_prev, mu, mu + d_next) at
(t - gap_prev, t, t + gap_next), where the gaps reach the same camera's neighbouring context
frames. With cuboid tracks the decoder takes the motion from the tracks instead.

``enable_dynamic_layer`` makes the inference model build primitives with that decoder,
keeping the released observed-sky cubemap and ISP affine (the learned sky head is not
released). ``gaussians_at`` evaluates the layer at a render time: positions are interpolated
piecewise-linearly between keyframes and the opacity is gated by the paper's smooth fade
f(x) = exp(-x^10), with x the time distance from the middle keyframe normalised by the gap
towards the outer keyframe on that side (x = 1 at t1 and t3; the paper does not spell out the
normalisation).
"""

from __future__ import annotations

import torch

from instant_nurec.model.backbone.decoders import KelvinDPTDecoder, KelvinPointQueryCADecoder
from instant_nurec.model.inference import KelvinInferenceModel
from instant_nurec.model.kelvin import KelvinInstantNuRec
from instant_nurec.primitives.kelvin_primitive import KelvinDynamicLayer, KelvinInstantNuRecPrimitive


FADE_EXPONENT = 10
MIN_FADE = 1e-3


def enable_dynamic_layer(model: KelvinInferenceModel) -> None:
    """Make ``model.reconstruct`` return primitives with a dynamic layer (dense decoders only)."""

    core = model.static_core
    if isinstance(core.decoder, KelvinPointQueryCADecoder) or not isinstance(core.decoder, KelvinDPTDecoder):
        raise ValueError("The dynamic layer needs the dense decoder (pa-front or pa-multiview)")
    released_reconstruct = model.reconstruct

    def reconstruct(context, cuboid_tracks=None) -> list[KelvinInstantNuRecPrimitive]:
        released = released_reconstruct(context, cuboid_tracks)  # observed sky + ISP affine
        # The decoder replaces predicted motion by cuboid motion whenever tracks are given,
        # so pass none when the clip has no tracks (e.g. our own data).
        if cuboid_tracks is not None and all(tracks is None or tracks.n_tracks == 0 for tracks in cuboid_tracks):
            cuboid_tracks = None
        _, _, _, time_remappings = KelvinInstantNuRec._grab_metainfo(context)
        latent = core.encoder.encode(context, core.scene_rescale)
        decoded = core.decoder.decode(latent, context, cuboid_tracks, time_remappings, core.scene_rescale)
        return [
            KelvinInstantNuRecPrimitive(
                static_layer=layers.static_layer,
                dynamic_layers=layers.dynamic_layers,
                sky_cubemap=primitive.sky_cubemap,
                sky_cubemap_mask=primitive.sky_cubemap_mask,
                affine_matrix=primitive.affine_matrix,
            )
            for primitive, layers in zip(released, decoded)
        ]

    model.reconstruct = reconstruct  # type: ignore[method-assign]


def _evaluate(layer: KelvinDynamicLayer, timestamp_us: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Positions and opacities of a three-keyframe dynamic layer at ``timestamp_us``."""

    t1, t2, t3 = (layer.keyframe_timestamps_us[:, k].to(torch.float64) for k in range(3))
    t = float(timestamp_us)
    after = t >= t2
    span = torch.where(after, t3 - t2, t2 - t1).clamp(min=1.0)
    x = (torch.where(after, t - t2, t2 - t) / span).float()  # 0 at t2, 1 at t1 / t3
    mu_prev, mu, mu_next = layer.keyframe_positions.unbind(dim=1)
    target = torch.where(after[:, None], mu_next, mu_prev)
    positions = mu + x.clamp(max=1.0)[:, None] * (target - mu)
    opacities = layer.max_densities[:, 0] * torch.exp(-x.pow(FADE_EXPONENT))
    return positions, opacities


def gaussians_at(primitive: KelvinInstantNuRecPrimitive, timestamp_us: int | None) -> dict[str, torch.Tensor]:
    """Static Gaussians plus the dynamic ones visible at ``timestamp_us`` (None: static only)."""

    static = primitive.static_layer
    gaussians = {
        "means": static.positions.float(),
        "quats": static.rotations.float(),
        "scales": static.scales.float(),
        "opacities": static.densities[:, 0].float(),
        "colors": static.rgb.float(),
    }
    if timestamp_us is None:
        return gaussians
    for layer in primitive.dynamic_layers:
        if len(layer) == 0:
            continue
        positions, opacities = _evaluate(layer, timestamp_us)
        visible = opacities > MIN_FADE
        extra = {
            "means": positions[visible],
            "quats": layer.rotations[visible],
            "scales": layer.scales[visible],
            "opacities": opacities[visible],
            "colors": layer.rgb[visible],
        }
        gaussians = {key: torch.cat([gaussians[key], extra[key].float()], dim=0) for key in gaussians}
    return gaussians
