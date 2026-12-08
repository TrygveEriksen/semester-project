"""Image and depth metrics as reported in the Instant NuRec paper (Tab. 1, Tab. 2).

RGB metrics replicate STORM's ``engine_storm.evaluate``, the Waymo protocol the
paper follows (NVlabs/GaussianSTORM):

* PSNR is ``-10 log10(MSE)`` per image over all pixels and channels, with the
  prediction clamped to [0, 1]; the reported value is the mean over images.
* SSIM is ``skimage.metrics.structural_similarity(pred, gt, data_range=1,
  channel_axis=-1)`` with its defaults: 7x7 uniform window, sample covariance,
  ``scipy.ndimage`` "reflect" (= symmetric) padding, K1=0.01, K2=0.03, and the
  3-pixel border cropped before averaging.
* Dynamic-region PSNR uses the MSE over masked pixels; dynamic-region SSIM is
  the mean of the full (uncropped) SSIM map over masked pixels. Both average
  only over images whose mask is non-empty.

Depth metrics follow the paper's text (Sec. 5.1): sparse LiDAR depth, a
per-frame least-squares scale ``s = sum(p g) / sum(p^2)`` fitted on all valid
pixels, then AbsRel ``mean(|s p - g| / g)`` and delta_1 ``mean(max(s p / g,
g / (s p)) < 1.25)``. The dynamic-region values reuse the full-frame scale.
Predictions are clamped to the GT range cap first (the usual Eigen-style
evaluation), so a sky-leak pixel rendered at kilometres cannot dominate the mean.
"""

from __future__ import annotations

import math

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F


SSIM_WINDOW = 7
SSIM_K1 = 0.01
SSIM_K2 = 0.03
DELTA1_THRESHOLD = 1.25


def psnr(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor | None = None) -> float:
    """PSNR of (H, W, 3) images in [0, 1]; ``mask`` (H, W) restricts the MSE."""

    if mask is not None:
        pred, gt = pred[mask], gt[mask]
    mse = F.mse_loss(pred.double(), gt.double()).item()
    return math.inf if mse == 0.0 else -10.0 * math.log10(mse)


def _box_filter_symmetric(x: torch.Tensor, size: int) -> torch.Tensor:
    """``scipy.ndimage.uniform_filter(x, size)`` over the last two dims of (C, H, W)."""

    pad = size // 2
    x = torch.cat([x[..., :pad].flip(-1), x, x[..., x.shape[-1] - pad :].flip(-1)], dim=-1)
    x = torch.cat([x[..., :pad, :].flip(-2), x, x[..., x.shape[-2] - pad :, :].flip(-2)], dim=-2)
    return F.avg_pool2d(x.unsqueeze(0), size, stride=1).squeeze(0)


def ssim_map(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Per-pixel, per-channel SSIM of (H, W, 3) images in [0, 1], as skimage's ``full=True`` map."""

    x = pred.permute(2, 0, 1).double()
    y = gt.permute(2, 0, 1).double()
    ux = _box_filter_symmetric(x, SSIM_WINDOW)
    uy = _box_filter_symmetric(y, SSIM_WINDOW)
    uxx = _box_filter_symmetric(x * x, SSIM_WINDOW)
    uyy = _box_filter_symmetric(y * y, SSIM_WINDOW)
    uxy = _box_filter_symmetric(x * y, SSIM_WINDOW)
    n = SSIM_WINDOW * SSIM_WINDOW
    cov_norm = n / (n - 1)
    vx = cov_norm * (uxx - ux * ux)
    vy = cov_norm * (uyy - uy * uy)
    vxy = cov_norm * (uxy - ux * uy)
    c1 = SSIM_K1**2
    c2 = SSIM_K2**2
    s = ((2 * ux * uy + c1) * (2 * vxy + c2)) / ((ux * ux + uy * uy + c1) * (vx + vy + c2))
    return s.permute(1, 2, 0)


def ssim(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor | None = None) -> float:
    """Mean SSIM; without ``mask`` the 3-pixel border is cropped exactly as skimage does."""

    s = ssim_map(pred, gt)
    if mask is not None:
        return s[mask].mean().item()
    pad = (SSIM_WINDOW - 1) // 2
    return s[pad:-pad, pad:-pad].mean().item()


def without_border(mask: torch.Tensor) -> torch.Tensor:
    """``mask`` minus skimage's 3-pixel SSIM border, for full-image SSIM over valid pixels."""

    pad = (SSIM_WINDOW - 1) // 2
    inner = torch.zeros_like(mask)
    inner[pad:-pad, pad:-pad] = True
    return mask & inner


@dataclass(frozen=True, slots=True)
class DepthMetrics:
    abs_rel: float
    delta1: float
    dynamic_abs_rel: float
    dynamic_delta1: float
    static_abs_rel: float  # outside the dynamic mask: what a model without a dynamic layer can get right
    static_delta1: float
    scale: float
    metric_abs_rel: float  # AbsRel without scale alignment (Instant NuRec predicts metric depth)
    n_valid: int
    n_dynamic: int
    pred_coverage: float  # fraction of LiDAR pixels where the render produced a finite depth


def _abs_rel_delta1(pred: torch.Tensor, gt: torch.Tensor) -> tuple[float, float]:
    ratio = pred / gt
    abs_rel = ((pred - gt).abs() / gt).mean().item()
    delta1 = (torch.maximum(ratio, 1.0 / ratio) < DELTA1_THRESHOLD).double().mean().item()
    return abs_rel, delta1


def depth_metrics(
    pred: torch.Tensor,
    gt: torch.Tensor,
    dynamic_mask: torch.Tensor | None = None,
    max_depth: float | None = None,
) -> DepthMetrics | None:
    """Scale-aligned AbsRel / delta_1 on pixels with LiDAR depth (``gt > 0``)."""

    if max_depth is not None:
        pred = pred.clamp(max=max_depth)
    lidar = gt > 0
    valid = lidar & torch.isfinite(pred) & (pred > 0)
    n_lidar = int(lidar.sum().item())
    n_valid = int(valid.sum().item())
    if n_valid == 0:
        return None
    p = pred[valid].double()
    g = gt[valid].double()
    scale = (p * g).sum() / (p * p).sum()
    abs_rel, delta1 = _abs_rel_delta1(scale * p, g)
    metric_abs_rel, _ = _abs_rel_delta1(p, g)

    dyn_abs_rel = dyn_delta1 = math.nan
    static_abs_rel, static_delta1 = abs_rel, delta1
    n_dynamic = 0
    if dynamic_mask is not None:
        dyn = dynamic_mask[valid]
        n_dynamic = int(dyn.sum().item())
        if n_dynamic > 0:
            dyn_abs_rel, dyn_delta1 = _abs_rel_delta1(scale * p[dyn], g[dyn])
        if n_dynamic < n_valid:
            static_abs_rel, static_delta1 = _abs_rel_delta1(scale * p[~dyn], g[~dyn])
    return DepthMetrics(
        abs_rel=abs_rel,
        delta1=delta1,
        dynamic_abs_rel=dyn_abs_rel,
        dynamic_delta1=dyn_delta1,
        static_abs_rel=static_abs_rel,
        static_delta1=static_delta1,
        scale=scale.item(),
        metric_abs_rel=metric_abs_rel,
        n_valid=n_valid,
        n_dynamic=n_dynamic,
        pred_coverage=n_valid / max(n_lidar, 1),
    )


# Columns averaged into the summary. Dynamic and depth columns are NaN for frames
# without a dynamic mask / LiDAR depth and are averaged over the remaining frames.
SUMMARY_COLUMNS = (
    "psnr",
    "ssim",
    "abs_rel",
    "delta1",
    "dynamic_psnr",
    "dynamic_ssim",
    "dynamic_abs_rel",
    "dynamic_delta1",
    "static_abs_rel",
    "static_delta1",
    "metric_abs_rel",
    "depth_scale",
    "depth_pred_coverage",
)


@dataclass
class MetricAccumulator:
    rows: list[dict] = field(default_factory=list)

    def add(self, row: dict) -> None:
        self.rows.append(row)

    def per_clip_summaries(self, split: str) -> dict:
        """Per-clip summaries and their unweighted mean (each clip counts once)."""

        clips = sorted({row.get("clip", "") for row in self.rows if row["split"] == split})
        per_clip = {clip: MetricAccumulator([r for r in self.rows if r.get("clip", "") == clip]).summary(split) for clip in clips}
        mean = {"n_clips": len(clips)}
        for column in SUMMARY_COLUMNS:
            values = np.array([summary[column] for summary in per_clip.values()], dtype=np.float64)
            values = values[np.isfinite(values)]
            mean[column] = float(values.mean()) if len(values) else math.nan
            mean[f"n_{column}"] = int(len(values))
        return {"per_clip": per_clip, "mean_over_clips": mean}

    def summary(self, split: str) -> dict:
        rows = [row for row in self.rows if row["split"] == split]
        result: dict = {"n_images": len(rows)}
        for column in SUMMARY_COLUMNS:
            values = np.array([row.get(column, math.nan) for row in rows], dtype=np.float64)
            values = values[np.isfinite(values)]
            result[column] = float(values.mean()) if len(values) else math.nan
            result[f"n_{column}"] = int(len(values))
        return result
