#!/usr/bin/env python3
"""Where in the image does a NuRec reconstruction fail? Compares a mode=val run's renders
(pred_rgb/cam_XX/NNNNNN.png, all frames at the val subsample) with the recorded frames and
pools the squared error by field angle (angle off the optical axis, from the camera's own
lens model) and by image region.

    radial_error.py <seq.json> <val_dir> <out.json> [--step 3]

cam_XX is matched to a camera by the best PSNR on a probe frame, so the camera order of the
val run doesn't need to be known. Ego-masked pixels and pixels past max_angle are skipped.
"""

import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, "/home/tryger/semester-project/ros2ncore")
from camera_timing import load_sequence  # noqa: E402
from ncore.sensors import FThetaCameraModel  # noqa: E402

BINS_DEG = np.arange(0, 95, 5)


def psnr(mse):
    return float(10 * np.log10(1.0 / mse)) if mse > 0 else float("inf")


def field_angle_map(params, w, h):
    """Field angle [deg] at the centre of each pixel of a w x h downsampled image."""
    W, H = (int(v) for v in params.resolution)
    sx, sy = W / w, H / h
    u, v = np.meshgrid((np.arange(w) + 0.5) * sx, (np.arange(h) + 0.5) * sy)
    pts = torch.from_numpy(np.stack([u.ravel(), v.ravel()], 1)).float()
    rays = FThetaCameraModel(params, device="cpu").image_points_to_camera_rays(pts)
    rays = torch.nn.functional.normalize(rays, dim=-1).numpy()
    return np.degrees(np.arccos(np.clip(rays[:, 2], -1, 1))).reshape(h, w)


def load_gt(cam, i, w, h):
    return cv2.resize(cam.get_frame_image_array(i), (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seq")
    ap.add_argument("val_dir")
    ap.add_argument("out")
    ap.add_argument("--step", type=int, default=3)
    a = ap.parse_args()

    seq = load_sequence(a.seq)
    cams = {c: seq.get_camera_sensor(c) for c in seq.camera_ids}
    result = {}
    for cdir in sorted(glob.glob(os.path.join(a.val_dir, "pred_rgb", "cam_*"))):
        frames = sorted(glob.glob(os.path.join(cdir, "*.png")))
        probe = len(frames) // 2
        pred0 = cv2.cvtColor(cv2.imread(frames[probe]), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        h, w = pred0.shape[:2]
        cam_id = max(
            (c for c in cams if cams[c].frames_count == len(frames)),
            key=lambda c: psnr(np.mean((load_gt(cams[c], probe, w, h) - pred0) ** 2)),
        )
        cam = cams[cam_id]
        p = cam.model_parameters
        theta = field_angle_map(p, w, h)
        valid = theta <= np.degrees(p.max_angle)
        ego = cam.get_mask_images().get("ego")
        if ego is not None:
            # any nonzero value is masked: ros2ncore writes 255, NVIDIA's clips write 2
            ego = cv2.resize((np.asarray(ego.convert("L")) > 0).astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
            valid &= ego == 0
        tbin = np.digitize(theta, BINS_DEG) - 1
        sse_bin = np.zeros(len(BINS_DEG))
        n_bin = np.zeros(len(BINS_DEG))
        err_img = np.zeros((h, w))
        n_img = 0
        for i in range(0, len(frames), a.step):
            pred = cv2.cvtColor(cv2.imread(frames[i]), cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            se = np.mean((load_gt(cam, i, w, h) - pred) ** 2, axis=2)
            err_img += se
            n_img += 1
            np.add.at(sse_bin, tbin[valid], se[valid])
            np.add.at(n_bin, tbin[valid], 1)
        err_img /= n_img
        # thirds of the image: vertical band (top/middle/bottom) x horizontal (left/centre/right)
        regions = {}
        for rn, rs in zip(["top", "middle", "bottom"], np.array_split(np.arange(h), 3)):
            for cn, cs in zip(["left", "centre", "right"], np.array_split(np.arange(w), 3)):
                m = valid[np.ix_(rs, cs)]
                regions[f"{rn}_{cn}"] = psnr(err_img[np.ix_(rs, cs)][m].mean()) if m.any() else None
        result[cam_id] = {
            "val_cam": os.path.basename(cdir),
            "frames_used": n_img,
            "max_angle_deg": float(np.degrees(p.max_angle)),
            "theta_max_in_image_deg": float(theta[valid].max()),
            "psnr_all": psnr(sse_bin.sum() / n_bin.sum()),
            "psnr_by_theta": {
                f"{int(BINS_DEG[k])}-{int(BINS_DEG[k]) + 5}": {"psnr": psnr(sse_bin[k] / n_bin[k]), "pixel_frac": float(n_bin[k] / n_bin.sum())}
                for k in range(len(BINS_DEG)) if n_bin[k] > 0
            },
            "psnr_by_region": regions,
        }
        np.save(a.out.replace(".json", f".{cam_id}.err.npy"), err_img)
        np.save(a.out.replace(".json", f".{cam_id}.theta.npy"), theta)
        print(cam_id, os.path.basename(cdir), f"{result[cam_id]['psnr_all']:.2f} dB", flush=True)
    json.dump(result, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
