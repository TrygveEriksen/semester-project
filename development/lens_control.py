#!/usr/bin/env python3
"""Control for the lens/mounting self-calibration: on top of each camera's *own* NCore lens
model (any FTheta), fit a mounting-rotation correction and a focal scale s (the true lens
maps a ray to radius s * the modelled one) from epipolar consistency with the known motion.
On a factory-calibrated rig (NVIDIA's clip) both should come out ~0 deg and ~1.000; on
ours they show how far the nominal mounting and datasheet lens are off.

    lens_control.py <seq.json> <match_cache_dir> <out.yaml> [--cameras ...]
"""
import argparse
import math
import os
import pickle
import sys

import numpy as np
import torch
import yaml

sys.path.insert(0, "/home/tryger/semester-project/ros2ncore")
import lens_calibration as lc  # noqa: E402
from camera_timing import load_sequence  # noqa: E402
from lens_calibration import Matches  # noqa: E402
from ncore.sensors import FThetaCameraModel  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("seq")
ap.add_argument("cache")
ap.add_argument("out")
ap.add_argument("--cameras", nargs="*")
ap.add_argument("--gap", type=int, default=4)
ap.add_argument("--every", type=int, default=3)
a = ap.parse_args()
dev = "cuda"
L = load_sequence(a.seq)
os.makedirs(a.cache, exist_ok=True)
results = {}
for cam_id in a.cameras or sorted(L.camera_ids):
    p = L.get_camera_sensor(cam_id).model_parameters
    path = os.path.join(a.cache, f"{cam_id}.gap{a.gap}.every{a.every}.pkl")
    if os.path.exists(path):
        m = pickle.load(open(path, "rb"))
    else:
        m = Matches(L, cam_id, a.gap, a.every, 2.0, 60)
        pickle.dump(m, open(path, "wb"))
    base = FThetaCameraModel(p, device=dev)
    pp = torch.as_tensor(np.asarray(p.principal_point, np.float64) + 0.5, device=dev)  # corner convention
    F0 = 1.0

    def rays(uv, f, cx, cy, k1, k2, base=base, pp=pp):
        # f is the focal *scale* here: the true image radius is f * the base model's
        r = base.image_points_to_camera_rays((pp + (uv - pp) / f).float()).double()
        return r / r.norm(dim=1, keepdim=True)

    lc.opencv_fisheye_rays = rays  # residuals() looks the ray model up at call time
    th_rays = rays(torch.as_tensor(m.uv_a, dtype=torch.float64, device=dev), 1.0, 0, 0, 0, 0)
    m.theta_start = torch.rad2deg(torch.arccos(th_rays[:, 2].clamp(-1, 1))).cpu().numpy()

    def fit(sel, scale_free):
        P = lambda v: torch.tensor(v, dtype=torch.float64, device=dev, requires_grad=True)  # noqa: E731
        lf, w = P(0.0), P([0.0, 0.0, 0.0])
        free = [w] + ([lf] if scale_free else [])
        prm = lambda: (torch.exp(lf), 0.0, 0.0, 0.0, 0.0, w)  # noqa: E731
        for scale in (8.0, 3.0, 1.0):
            opt = torch.optim.LBFGS(free, lr=1.0, max_iter=300, line_search_fn="strong_wolfe")

            def closure():
                opt.zero_grad()
                rb, ra, ok = lc.residuals(m, sel, prm(), dev)
                loss = 0.5 * (torch.log1p((rb[ok] / scale) ** 2) + torch.log1p((ra[ok] / scale) ** 2)).mean()
                loss.backward()
                return loss

            opt.step(closure)
        return tuple(v.detach() if torch.is_tensor(v) else v for v in prm())

    even, odd, allp = m.pair % 2 == 0, m.pair % 2 == 1, np.ones(len(m.pair), bool)
    zero = (1.0, 0.0, 0.0, 0.0, 0.0, torch.zeros(3, dtype=torch.float64, device=dev))
    rec = {"matches": int(len(m.pair)), "heldout_start_px": lc.ring_report(m, odd, zero, dev)["all"]["median_px"]}
    for name, sf in (("rotation", False), ("rotation_scale", True)):
        fe, fo, fa = fit(even, sf), fit(odd, sf), fit(allp, sf)
        rec[name] = {
            "rot_deg": [round(float(x), 3) for x in np.degrees(fa[5].cpu().numpy())],
            "rot_deg_even_odd": [[round(float(x), 2) for x in np.degrees(f[5].cpu().numpy())] for f in (fe, fo)],
            "focal_scale": round(float(fa[0]), 4),
            "focal_scale_even_odd": [round(float(fe[0]), 4), round(float(fo[0]), 4)],
            "heldout_px": lc.ring_report(m, odd, fe, dev)["all"]["median_px"],
        }
    results[cam_id] = rec
    print(cam_id, rec, flush=True)
yaml.safe_dump(results, open(a.out, "w"), sort_keys=False)
