#!/usr/bin/env python3
"""Per-camera val PSNR split by how fast the car is turning at each frame (ghosting during
turns shows up as a drop at high yaw rate):
    turn_psnr.py <seq.json> "<label>=<val metrics.yaml>" ...
"""
import sys

import numpy as np
import yaml

sys.path.insert(0, "/home/tryger/semester-project/ros2ncore")
from camera_timing import load_sequence  # noqa: E402

BINS = [0, 3, 8, 13, 100]  # |yaw rate| deg/s
L = load_sequence(sys.argv[1])
pg = L.pose_graph


def yaw_rate(t_us):
    t = np.asarray(t_us, dtype=np.int64)
    P0 = pg.evaluate_poses("rig", "world", (t - 100_000).astype(np.uint64))
    P1 = pg.evaluate_poses("rig", "world", (t + 100_000).astype(np.uint64))
    d = np.arctan2(P1[:, 1, 0], P1[:, 0, 0]) - np.arctan2(P0[:, 1, 0], P0[:, 0, 0])
    return np.degrees(np.angle(np.exp(1j * d))) / 0.2


runs = {}
for spec in sys.argv[2:]:
    label, path = spec.split("=", 1)
    m = yaml.safe_load(open(path))
    cams = list(m["metrics"]["per_sequence"].values())[0]["per_camera"]
    # key frames by their order within the camera (runs with different camera timing stamp
    # the same frame differently); keep the stamp for the yaw rate
    runs[label] = {c: {i: (e["timestamp_us_end"], e["value"]) for i, e in enumerate(sorted(d["test/psnr"], key=lambda e: e["timestamp_us_end"]))}
                   for c, d in cams.items()}

cams = sorted(set.intersection(*[set(r) for r in runs.values()]))
hdr = "  ".join(f"|yaw|{lo}-{hi}" for lo, hi in zip(BINS[:-1], BINS[1:]))
for c in cams:
    common = sorted(set.intersection(*[set(r[c]) for r in runs.values()]))
    first = next(iter(runs.values()))[c]
    yr = np.abs(yaw_rate([first[i][0] for i in common]))
    b = np.digitize(yr, BINS) - 1
    counts = [int((b == k).sum()) for k in range(len(BINS) - 1)]
    print(f"== {c}   frames per bin {counts}   ({hdr} deg/s)")
    for label, r in runs.items():
        v = np.array([r[c][i][1] for i in common])
        print(f"   {label:28s} all {v.mean():6.2f}  " + "  ".join(f"{v[b == k].mean():6.2f}" if (b == k).any() else "   -  " for k in range(len(BINS) - 1)))
