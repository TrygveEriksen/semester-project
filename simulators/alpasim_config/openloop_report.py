#!/usr/bin/env python3
"""Score the driver's open-loop plans against the recorded ego trajectory.

Usage (in AlpaSim's base image): openloop_report.py <log dir> <scene.usdz>

For every drive response in the rollout log, compare the planned rig position
H seconds ahead with where the recorded rig actually was at that time, split
into along-track error (planned too far = too fast, positive) and cross-track
error (planned left of the recording, positive), in the recorded rig frame at
the plan's start. Also compares the plan's average speed over its first 2 s
with the recorded one. Prints a per-step table and a summary, and writes
openloop_report.csv into the log dir.

Plans are the driver's local->rig poses, in the same scene frame as
T_rig_worlds; the 0 s row checks that (it should be ~0 m).
"""

import asyncio
import csv
import glob
import json
import os
import sys
import zipfile

import numpy as np
from alpasim_utils.logs import async_read_pb_log

HORIZONS_S = (0.0, 1.0, 2.0, 3.0)
SPEED_HORIZON_S = 2.0


async def read_plans(asl_path):
    """[(time_now_us, plan_t_us[N], plan_xyz[N,3])] in log order."""
    plans, time_now_us = [], None
    async for entry in async_read_pb_log(asl_path):
        kind = entry.WhichOneof("log_entry")
        if kind == "driver_request":
            time_now_us = entry.driver_request.time_now_us
        elif kind == "driver_return" and time_now_us is not None:
            poses = entry.driver_return.trajectory.poses
            if poses:
                t = np.array([p.timestamp_us for p in poses], dtype=np.float64)
                xyz = np.array([[p.pose.vec.x, p.pose.vec.y, p.pose.vec.z] for p in poses])
                plans.append((time_now_us, t, xyz))
            time_now_us = None
    return plans


def interp(t_query, t, values):
    return np.stack([np.interp(t_query, t, values[:, i]) for i in range(values.shape[1])], axis=-1)


def main(log_dir, usdz_path):
    (asl_path,) = glob.glob(f"{log_dir}/**/rollouts/**/*.asl", recursive=True)
    plans = asyncio.run(read_plans(asl_path))
    rig = json.loads(zipfile.ZipFile(usdz_path).read("rig_trajectories.json"))
    (trajectory,) = rig["rig_trajectories"]
    rec_t = np.array(trajectory["T_rig_world_timestamps_us"], dtype=np.float64)
    rec_T = np.array(trajectory["T_rig_worlds"], dtype=np.float64)
    rec_xyz = rec_T[:, :3, 3]
    rec_fwd = rec_T[:, :3, 0]
    t0 = plans[0][0] if plans else 0

    rows = []
    for now_us, plan_t, plan_xyz in plans:
        fwd = interp(now_us, rec_t, rec_fwd)[:2]
        fwd /= np.linalg.norm(fwd)
        left = np.array([-fwd[1], fwd[0]])
        row = {"t_s": (now_us - t0) / 1e6}
        for h in HORIZONS_S:
            tq = now_us + h * 1e6
            if tq > min(plan_t[-1], rec_t[-1]):
                row.update({f"along_{h:g}s": np.nan, f"cross_{h:g}s": np.nan, f"err_{h:g}s": np.nan})
                continue
            delta = interp(tq, plan_t, plan_xyz)[:2] - interp(tq, rec_t, rec_xyz)[:2]
            row.update({
                f"along_{h:g}s": float(delta @ fwd),
                f"cross_{h:g}s": float(delta @ left),
                f"err_{h:g}s": float(np.linalg.norm(delta)),
            })
        tq = now_us + SPEED_HORIZON_S * 1e6
        if tq <= min(plan_t[-1], rec_t[-1]):
            planned = interp(np.array([now_us, tq]), plan_t, plan_xyz)
            recorded = interp(np.array([now_us, tq]), rec_t, rec_xyz)
            row["plan_speed"] = float(np.linalg.norm(planned[1, :2] - planned[0, :2]) / SPEED_HORIZON_S)
            row["rec_speed"] = float(np.linalg.norm(recorded[1, :2] - recorded[0, :2]) / SPEED_HORIZON_S)
        else:
            row["plan_speed"] = row["rec_speed"] = np.nan
        rows.append(row)

    print(f"{len(rows)} plans over {rows[-1]['t_s']:.1f} s ({asl_path})")
    print("  t[s] |   err@0s |  along/cross @1s |  along/cross @2s |  along/cross @3s | speed plan/rec [m/s]")
    for r in rows:
        f = lambda k: f"{r[k]:6.2f}" if np.isfinite(r[k]) else "     -"
        print(f"{r['t_s']:6.1f} | {f('err_0s')}   | {f('along_1s')} {f('cross_1s')}   | "
              f"{f('along_2s')} {f('cross_2s')}   | {f('along_3s')} {f('cross_3s')}   | "
              f"{f('plan_speed')} / {f('rec_speed')}")

    print("\nSummary (mean over plans; along > 0 = planned too far ahead, cross > 0 = left of recording):")
    for h in HORIZONS_S[1:]:
        err = np.array([r[f"err_{h:g}s"] for r in rows])
        along = np.array([r[f"along_{h:g}s"] for r in rows])
        cross = np.array([r[f"cross_{h:g}s"] for r in rows])
        ok = np.isfinite(err)
        print(f"  @{h:g}s: error {np.mean(err[ok]):5.2f} m (median {np.median(err[ok]):5.2f}), "
              f"along {np.mean(along[ok]):+5.2f} m, |cross| {np.mean(np.abs(cross[ok])):5.2f} m, "
              f"within 1 m: {np.mean(err[ok] < 1.0) * 100:3.0f}% of {ok.sum()} plans")
    plan_speed = np.array([r["plan_speed"] for r in rows])
    rec_speed = np.array([r["rec_speed"] for r in rows])
    ok = np.isfinite(plan_speed) & (rec_speed > 0.5)
    print(f"  speed over first {SPEED_HORIZON_S:g} s: planned {np.mean(plan_speed[ok]):.1f} m/s vs "
          f"recorded {np.mean(rec_speed[ok]):.1f} m/s (ratio {np.median(plan_speed[ok] / rec_speed[ok]):.2f} median, "
          f"where the car moved)")

    out = os.path.join(log_dir, "openloop_report.csv")
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nPer-plan values written to {out}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
