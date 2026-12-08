# SPDX-License-Identifier: Apache-2.0

import math

import numpy as np
import pytest
import torch

from instant_nurec.evaluate.metrics import MetricAccumulator, depth_metrics, psnr, ssim, ssim_map
from instant_nurec.evaluate.protocols import StormWindow, chunk_target_indices, storm_target_indices


def _images(seed: int = 0, height: int = 40, width: int = 56) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    gt = torch.rand(height, width, 3, generator=generator)
    pred = (gt + 0.1 * torch.randn(height, width, 3, generator=generator)).clamp(0, 1)
    return pred, gt


def test_ssim_matches_skimage_as_used_by_storm():
    skimage_metrics = pytest.importorskip("skimage.metrics")
    pred, gt = _images()
    mask = torch.zeros(pred.shape[:2], dtype=torch.bool)
    mask[5:20, 10:50] = True
    mask[0, 0] = True  # border pixels count in the masked (dynamic) variant

    full_score, full_map = skimage_metrics.structural_similarity(
        pred.numpy(), gt.numpy(), data_range=1.0, channel_axis=-1, full=True
    )
    assert ssim(pred, gt) == pytest.approx(full_score, abs=1e-6)
    np.testing.assert_allclose(ssim_map(pred, gt).numpy(), full_map, atol=1e-6)
    assert ssim(pred, gt, mask) == pytest.approx(full_map[mask.numpy()].mean(), abs=1e-6)


def test_psnr_matches_storm_definition():
    pred, gt = _images(1)
    mse = torch.mean((pred.double() - gt.double()) ** 2).item()
    assert psnr(pred, gt) == pytest.approx(-10 * math.log10(mse), rel=1e-12)
    mask = torch.zeros(pred.shape[:2], dtype=torch.bool)
    mask[:10] = True
    masked_mse = torch.mean((pred[:10].double() - gt[:10].double()) ** 2).item()
    assert psnr(pred, gt, mask) == pytest.approx(-10 * math.log10(masked_mse), rel=1e-12)


def test_depth_metrics_are_scale_invariant_and_ignore_missing_lidar():
    gt = torch.zeros(4, 5)
    gt[1:3, 1:4] = torch.tensor([[5.0, 10.0, 20.0], [8.0, 16.0, 40.0]])
    pred = gt * 0.5 + 3.0 * (gt == 0)  # half-scale prediction; values where LiDAR is missing are ignored
    dynamic = torch.zeros_like(gt, dtype=torch.bool)
    dynamic[2, 3] = True
    result = depth_metrics(pred, gt, dynamic)
    assert result.scale == pytest.approx(2.0)
    assert result.abs_rel == pytest.approx(0.0, abs=1e-12)
    assert result.delta1 == 1.0
    assert result.metric_abs_rel == pytest.approx(0.5)
    assert result.n_valid == 6 and result.n_dynamic == 1
    assert result.dynamic_abs_rel == pytest.approx(0.0, abs=1e-12)


def test_depth_delta1_threshold():
    gt = torch.tensor([[10.0, 10.0]])
    pred = torch.tensor([[10.0, 20.0]])  # LS scale 0.6 -> 6 and 12: ratios 1.67 (fail) and 1.2 (pass)
    result = depth_metrics(pred, gt)
    assert result.scale == pytest.approx(0.6)
    assert result.delta1 == 0.5


def test_accumulator_averages_dynamic_metrics_over_frames_with_a_mask():
    accumulator = MetricAccumulator()
    accumulator.add({"split": "target", "psnr": 20.0, "ssim": 0.5, "dynamic_psnr": 10.0})
    accumulator.add({"split": "target", "psnr": 30.0, "ssim": 0.7})
    summary = accumulator.summary("target")
    assert summary["psnr"] == 25.0 and summary["n_psnr"] == 2
    assert summary["dynamic_psnr"] == 10.0 and summary["n_dynamic_psnr"] == 1


def test_storm_targets_are_the_16_non_context_frames():
    window = StormWindow()
    timestamps = np.arange(0, 3_000_000, 100_000, dtype=np.uint64)  # 10 Hz camera
    context = [0, 5, 10, 15]
    assert storm_target_indices(window, context, timestamps) == [1, 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 16, 17, 18, 19]

    timestamps_30hz = np.arange(0, 3_000_000, 33_333, dtype=np.uint64)
    targets = storm_target_indices(window, [0, 15, 30, 45], timestamps_30hz)
    assert len(targets) == 16 and targets[0] == 3 and targets[-1] == 57


def test_storm_window_count_and_chunk_targets():
    window = StormWindow()
    assert window.n_windows(0, 1_899_999) == 0
    assert window.n_windows(0, 1_900_000) == 1
    assert window.n_windows(0, 20_000_000) == 10
    assert chunk_target_indices([2, 5, 9], stride=1) == [3, 4, 6, 7, 8]
    assert chunk_target_indices([2, 5, 9], stride=2) == [3, 6, 8]


def test_dynamic_layer_interpolates_keyframes_and_fades_outside():
    from instant_nurec.evaluate.dynamic import _evaluate
    from instant_nurec.primitives.kelvin_primitive import KelvinDynamicLayer

    layer = KelvinDynamicLayer(
        max_densities=torch.tensor([[0.8]]),
        keyframe_positions=torch.tensor([[[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [2.0, 0.0, 0.0]]]),
        keyframe_timestamps_us=torch.tensor([[0, 1_000, 3_000]]),
        rotations=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        scales=torch.ones(1, 3),
        rgb=torch.ones(1, 3),
    )
    positions, opacities = _evaluate(layer, 1_000)
    assert positions[0, 0].item() == pytest.approx(0.0) and opacities.item() == pytest.approx(0.8)
    positions, opacities = _evaluate(layer, 2_000)  # halfway to the next keyframe
    assert positions[0, 0].item() == pytest.approx(1.0) and opacities.item() == pytest.approx(0.8 * math.exp(-(0.5**10)))
    positions, opacities = _evaluate(layer, 500)  # halfway to the previous keyframe
    assert positions[0, 0].item() == pytest.approx(-0.5)
    positions, opacities = _evaluate(layer, 3_000)
    assert positions[0, 0].item() == pytest.approx(2.0) and opacities.item() == pytest.approx(0.8 * math.exp(-1))
    positions, opacities = _evaluate(layer, 4_000)  # beyond the last keyframe: held in place, faded out
    assert positions[0, 0].item() == pytest.approx(2.0) and opacities.item() < 1e-3
