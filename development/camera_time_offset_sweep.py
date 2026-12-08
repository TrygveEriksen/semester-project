#!/usr/bin/env python3
"""Estimate each camera's clock offset against the trajectory by lidar-to-image
edge alignment.

For a set of camera frames, nearby (motion-compensated) lidar sweeps are put in
the world frame with the sequence's poses, then projected into the image with
the camera pose evaluated at  frame_timestamp + dt  for each dt in a sweep.
Depth discontinuities of the projected points are scored against the image's
edge map; the dt with the best score is the offset that makes camera and
trajectory agree. Pure-latency errors give the same peak on every camera; an
extrinsic error does not move with dt.

Usage: camera_time_offset_sweep.py <sequence.json> [--cameras ...] [--frames N]
           [--dt-ms-max 200] [--dt-ms-step 5] [--out results.json]
dt > 0 means the camera saw the scene LATER than its timestamp says, i.e. add
dt to the camera's timestamps (time_offsets_s in ros2ncore's extrinsics file).
"""

import argparse
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from upath import UPath

import ncore.data as nd
import ncore.data.v4 as v4
from ncore.sensors import FThetaCameraModel

SCALE = 0.5  # work at half resolution (960x540)


def load_sequence(json_path):
    meta = json.load(open(json_path))
    d = os.path.dirname(os.path.abspath(json_path))
    paths = [UPath(os.path.join(d, c["path"])) for c in meta["component_stores"]]
    return v4.SequenceLoaderV4(
        v4.SequenceComponentGroupsReader(paths, open_consolidated=False),
        poses_component_group_name="default",
        intrinsics_component_group_name="default",
        masks_component_group_name="default",
        cuboids_component_group_name="default",
    )


def dejitter(stamps_us):
    """Fit the stamps of a fixed-rate camera to t = a + b * n (n = frame slot,
    counting dropped frames), dropping >3 sigma outliers; returns the fitted
    stamps. Removes per-frame stamp jitter but keeps any constant latency."""
    t = stamps_us.astype(np.float64)
    d = np.diff(t)
    period = np.median(d)
    # Sequential frame slots; only a gap well past jitter (>= 2.5 periods) counts
    # as dropped frames. Rounding every interval mis-counts bursty arrivals.
    step = np.where(d >= 2.5 * period, np.round(d / period), 1.0)
    n = np.concatenate([[0], np.cumsum(step)])
    keep = np.ones(len(t), bool)
    for _ in range(5):
        b, a = np.polyfit(n[keep], t[keep], 1)
        r = t - (a + b * n)
        keep = np.abs(r) < 3 * r[keep].std() + 1.0
    return (a + b * n).astype(np.int64), r


def image_edge_map(img, valid, dev):
    """Gradient magnitude of the grey image, normalised and blurred to give the
    score a basin a few pixels wide."""
    g = torch.as_tensor(img, dtype=torch.float32, device=dev).mean(-1)[None, None] / 255.0
    g = F.interpolate(g, scale_factor=SCALE, mode="area")
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32, device=dev)[None, None] / 8
    gx = F.conv2d(g, kx, padding=1)
    gy = F.conv2d(g, kx.transpose(2, 3), padding=1)
    e = torch.sqrt(gx**2 + gy**2)
    e = e * torch.as_tensor(valid, device=dev)[None, None]
    e = e / (e.flatten().quantile(0.99) + 1e-6)
    e = e.clamp(max=1.0)
    k = torch.arange(-6, 7, dtype=torch.float32, device=dev)
    k = torch.exp(-(k**2) / (2 * 2.0**2))
    k = k / k.sum()
    e = F.conv2d(e, k[None, None, None, :], padding=(0, 6))
    e = F.conv2d(e, k[None, None, :, None], padding=(6, 0))
    return e[0, 0]


def depth_edges(uv, z, h, w, dev):
    """Sparse depth image (nearest return per pixel) and its discontinuity map:
    log(max/min) of valid depths in a 5x5 window, at foreground pixels only."""
    D = torch.full((h * w,), float("inf"), device=dev)
    idx = uv[:, 1] * w + uv[:, 0]
    D.scatter_reduce_(0, idx, z, reduce="amin")
    D = D.view(1, 1, h, w)
    have = torch.isfinite(D)
    Dmin = -F.max_pool2d(torch.where(have, -D, torch.full_like(D, -1e9)), 5, 1, 2)
    Dmax = F.max_pool2d(torch.where(have, D, torch.zeros_like(D)), 5, 1, 2)
    disc = torch.log(Dmax.clamp(min=1e-3) / Dmin.clamp(min=1e-3)).clamp(min=0, max=2.0)
    # keep the near side of each discontinuity: that's where the image edge is
    near = have & (D <= Dmin * 1.05)
    disc = torch.where(near & (disc > 0.15), disc, torch.zeros_like(disc))
    return disc[0, 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sequence_json")
    ap.add_argument("--cameras", nargs="*")
    ap.add_argument("--lidar")
    ap.add_argument("--frames", type=int, default=40, help="camera frames per camera")
    ap.add_argument("--sweeps", type=int, default=1, help="lidar sweeps each side of the frame")
    ap.add_argument("--dt-ms-max", type=float, default=200)
    ap.add_argument("--dt-ms-step", type=float, default=5)
    ap.add_argument("--min-speed", type=float, default=1.0, help="skip frames slower than this (m/s)")
    ap.add_argument("--max-range", type=float, default=40.0)
    ap.add_argument("--dejitter", action="store_true", help="fit stamps to the camera's fixed frame rate first")
    ap.add_argument("--out")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    L = load_sequence(args.sequence_json)
    cams = args.cameras or sorted(L.camera_ids)
    lidar = L.get_lidar_sensor(args.lidar or sorted(L.lidar_ids)[0])
    pg = L.pose_graph
    lidar_end = lidar.get_frames_timestamps_us(nd.FrameTimepoint.END).astype(np.int64)
    dts_us = np.arange(-args.dt_ms_max, args.dt_ms_max + 1e-9, args.dt_ms_step) * 1000

    sweep_cache = {}

    def world_points(i):
        if i not in sweep_cache:
            pc = lidar.get_frame_point_cloud(i, motion_compensation=True, with_start_points=False)
            T = lidar.get_frames_T_sensor_target("world", np.array([i]))[0]
            p = pc.xyz_m_end
            p = p[np.linalg.norm(p, axis=1) < args.max_range]
            sweep_cache[i] = (p @ T[:3, :3].T + T[:3, 3]).astype(np.float32)
        return sweep_cache[i]

    def rig_speed(t_us):
        P = pg.evaluate_poses("rig", "world", np.array([t_us - 50_000, t_us + 50_000], dtype=np.uint64))
        return np.linalg.norm(P[1][:3, 3] - P[0][:3, 3]) / 0.1

    results = {}
    for cam_id in cams:
        cam = L.get_camera_sensor(cam_id)
        model = FThetaCameraModel(cam.model_parameters, device=dev)
        W, H = cam.model_parameters.resolution
        w, h = int(W * SCALE), int(H * SCALE)
        masks = cam.get_mask_images() or {}
        valid = np.ones((h, w), np.float32)
        for m in masks.values():  # ego mask: nonzero = ego vehicle
            mm = np.asarray(m.convert("L").resize((w, h))) > 0
            valid[mm] = 0
        # stamps the converter assigned = END of the readout (message stamp)
        stamps = cam.get_frames_timestamps_us(nd.FrameTimepoint.END).astype(np.int64)
        readout = stamps - cam.get_frames_timestamps_us(nd.FrameTimepoint.START).astype(np.int64)
        if args.dejitter:
            stamps, resid = dejitter(stamps)
            print(f"{cam_id:26s} dejitter: stamp residual std {resid.std()/1e3:.2f} ms, max {np.abs(resid).max()/1e3:.1f} ms", flush=True)
        lo, hi = lidar_end[0] + 300_000, lidar_end[-1] - 300_000
        cand = np.where((stamps > lo) & (stamps < hi))[0]
        picked = [i for i in cand[np.linspace(0, len(cand) - 1, args.frames * 3).astype(int)]
                  if rig_speed(stamps[i]) >= args.min_speed][: args.frames]
        scores = np.zeros((len(picked), len(dts_us)))
        for k, fi in enumerate(picked):
            t = stamps[fi]
            # readout midpoint: the pose a global-shutter model should use
            t_mid = t - readout[fi] // 2
            j = int(np.argmin(np.abs(lidar_end - t)))
            pts = np.concatenate([world_points(i) for i in range(max(0, j - args.sweeps), min(len(lidar_end), j + args.sweeps + 1))])
            pts_t = torch.as_tensor(pts, device=dev)
            E = image_edge_map(cam.get_frame_image_array(fi), valid, dev)
            ts = (t_mid + dts_us).astype(np.uint64)
            T_world_cam = pg.evaluate_poses("world", cam_id, ts)  # world -> camera, one per dt
            for n, Tw in enumerate(T_world_cam):
                Tw = torch.as_tensor(Tw, dtype=torch.float32, device=dev)
                pc = pts_t @ Tw[:3, :3].T + Tw[:3, 3]
                z = pc.norm(dim=1)
                ret = model.camera_rays_to_pixels(pc)
                px = ret.pixels if hasattr(ret, "pixels") else ret[0]
                ok = ret.valid_flag if hasattr(ret, "valid_flag") else ret[1]
                uv = (px[ok].float() * SCALE).long()
                zz = z[ok]
                inb = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
                uv, zz = uv[inb], zz[inb]
                if len(zz) < 500:
                    continue
                De = depth_edges(uv, zz, h, w, dev)
                scores[k, n] = float((De * E).sum() / (De.sum() + 1e-6))
        # normalise per frame so each frame votes equally, then average
        sn = (scores - scores.mean(1, keepdims=True)) / (scores.std(1, keepdims=True) + 1e-9)
        curve = sn.mean(0)
        best = float(dts_us[int(np.argmax(curve))] / 1000)
        per_frame_best = dts_us[np.argmax(scores, 1)] / 1000
        results[cam_id] = {
            "best_dt_ms": best,
            "per_frame_best_dt_ms_median": float(np.median(per_frame_best)),
            "per_frame_best_dt_ms_iqr": [float(np.percentile(per_frame_best, 25)), float(np.percentile(per_frame_best, 75))],
            "n_frames": len(picked),
            "dt_ms": (dts_us / 1000).tolist(),
            "curve": curve.tolist(),
        }
        print(f"{cam_id:26s} best dt = {best:+7.1f} ms  (per-frame median {np.median(per_frame_best):+7.1f}, "
              f"IQR {np.percentile(per_frame_best,25):+.0f}..{np.percentile(per_frame_best,75):+.0f} ms, {len(picked)} frames)", flush=True)

    if args.out:
        json.dump(results, open(args.out, "w"))


if __name__ == "__main__":
    main()
