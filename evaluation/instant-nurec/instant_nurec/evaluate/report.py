"""Image resizing, comparison images and result files shared by the evaluation entry points."""

from __future__ import annotations

import csv
import json

from pathlib import Path

import torch
import torch.nn.functional as F

from PIL import Image


# Published numbers to compare against.
PAPER_REFERENCE: dict[str, dict] = {
    "storm": {
        "source": "Instant NuRec, Tab. 1: Waymo Open Dataset val, STORM protocol, 240x160",
        "psnr": 28.26,
        "ssim": 0.859,
        "abs_rel": 0.076,
        "delta1": 0.937,
        "dynamic_psnr": 24.93,
        "dynamic_ssim": 0.793,
        "dynamic_abs_rel": 0.085,
        "dynamic_delta1": 0.922,
    },
    "chunk": {
        "source": "Instant NuRec, Tab. 2: NVIDIA internal val split, full model (Dense)",
        "psnr": 29.93,
        "ssim": 0.793,
        "abs_rel": 0.069,
        "delta1": 0.950,
    },
    "nurec": {
        "source": "NuRec per-scene baseline, Fig. 7: NVIDIA internal val split",
        "psnr": 34.38,
    },
}

SUMMARY_KEYS = ("psnr", "ssim", "abs_rel", "delta1", "dynamic_psnr", "dynamic_ssim", "dynamic_abs_rel", "dynamic_delta1")
LEADING_COLUMNS = ["sequence_id", "clip", "chunk", "camera_id", "frame_idx", "timestamp_us", "split"]


def resize_image(image: torch.Tensor, size: tuple[int, int] | None, mode: str) -> torch.Tensor:
    """Resize (H, W) or (H, W, C) to ``size`` = (width, height); bilinear uses antialiasing."""

    if size is None or (image.shape[1], image.shape[0]) == tuple(size):
        return image
    x = image if image.ndim == 3 else image.unsqueeze(-1)
    x = x.permute(2, 0, 1).unsqueeze(0).float()
    if mode == "nearest":
        x = F.interpolate(x, size=(size[1], size[0]), mode="nearest")
    else:
        x = F.interpolate(x, size=(size[1], size[0]), mode="bilinear", align_corners=False, antialias=True)
    x = x[0].permute(1, 2, 0)
    return (x if image.ndim == 3 else x[..., 0]).to(image.dtype)


def save_comparison(path: Path, pred: torch.Tensor, gt: torch.Tensor, dynamic: torch.Tensor | None) -> None:
    """Prediction | ground truth | |error| (0..0.25) | dynamic mask over the ground truth."""

    error = (pred - gt).abs().mean(-1, keepdim=True).clamp(0, 0.25).div(0.25).expand(-1, -1, 3)
    panels = [pred, gt, error]
    if dynamic is not None:
        panels.append(gt * 0.4 + dynamic[..., None].float() * torch.tensor([0.6, 0.0, 0.0], device=gt.device))
    pixels = (torch.cat(panels, dim=1).clamp(0, 1) * 255).round().byte().cpu().numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(path)


def format_summary(summary: dict, reference: dict) -> str:
    lines = [f"{'metric':<18}{'this run':>10}{'paper':>10}   n", "-" * 44]
    for key in SUMMARY_KEYS:
        paper = reference.get(key)
        paper_str = f"{paper:>10.3f}" if paper is not None else f"{'-':>10}"
        lines.append(f"{key:<18}{summary[key]:>10.3f}{paper_str}   {summary[f'n_{key}']}")
    lines.append(f"(paper: {reference['source']})")
    return "\n".join(lines)


def write_results(out_dir: Path, summary: dict, rows: list[dict], reference: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    columns = sorted({key for row in rows for key in row})
    with open(out_dir / "per_frame.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=LEADING_COLUMNS + [c for c in columns if c not in LEADING_COLUMNS])
        writer.writeheader()
        writer.writerows(rows)
    print(format_summary(summary["target"], reference), flush=True)
    if len(summary.get("per_clip", {})) > 1:
        print(f"mean over {summary['mean_over_clips']['n_clips']} clips (each counts once):", flush=True)
        print(format_summary(summary["mean_over_clips"], reference), flush=True)
    print(f"Wrote {out_dir / 'summary.json'} and {out_dir / 'per_frame.csv'}", flush=True)
