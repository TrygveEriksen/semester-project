#!/usr/bin/env python3
"""Pick the frames for the render-comparison figures by a rule that ignores the results.

Candidates are the front-camera held-out frames that every compared method was scored on.
Per dataset: the *turn* is the candidate with the highest yaw rate of the front camera, the
*straight* the one with the lowest yaw rate among candidates at or above the median speed.
Yaw rate and speed come from the camera poses over +-0.5 s; nothing here reads a metric.
Writes nurec-output/full_bag_eval/figure_frames.json.
"""

from __future__ import annotations

import json
import os
import sys

from pathlib import Path

import numpy as np
import pandas as pd

WORK_DEFAULT = Path(os.environ.get("WORK", Path.home() / "semester-project"))
sys.path.insert(0, os.environ.get("INSTANT_NUREC_REPO", str(WORK_DEFAULT / "instant-nurec")))

import ncore.data  # noqa: E402

from upath import UPath  # noqa: E402

from instant_nurec.utils import ncore_utils  # noqa: E402


WORK = WORK_DEFAULT
OUT = Path(os.environ.get("OUTPUT_DIR", WORK / "nurec-output"))
NVIDIA_CLIP = Path(os.environ.get("INSTANT_NUREC_REPO", WORK / "instant-nurec")) / "demo_clip/clips/000da9de-0ee5-465a-9a2d-e7e91d3016bb"
HALF_WINDOW_S = 0.5


def keys(path: Path, camera: str) -> set[tuple[str, int]]:
    df = pd.read_csv(path)
    df = df[(df["split"] == "target") & (df["camera_id"] == camera)]
    return set(zip(df["clip"], df["frame_idx"]))


def motion(json_path: Path, camera: str, frames: list[int]) -> pd.DataFrame:
    _, _, paths = ncore_utils.parse_sequence_meta_file(UPath(str(json_path)))
    seq = ncore_utils.create_sequence_loader(dataset_paths=paths, open_consolidated=True,
                                             v4_poses_component_group="default", v4_intrinsics_component_group="default",
                                             v4_masks_component_group="default", v4_cuboids_component_group="default")
    sensor = seq.get_camera_sensor(camera)
    n = sensor.frames_count
    t = sensor.get_frames_timestamps_us(ncore.data.FrameTimepoint.END).astype(np.int64) / 1e6
    T = sensor.get_frames_T_sensor_target("world", np.arange(n), ncore.data.FrameTimepoint.END)
    forward, down, position = T[:, :3, 2], T[:, :3, 1], T[:, :3, 3]
    heading = np.unwrap(np.arctan2(forward[:, 1], forward[:, 0]))
    rows = []
    for f in frames:
        a = int(np.searchsorted(t, t[f] - HALF_WINDOW_S))
        b = min(int(np.searchsorted(t, t[f] + HALF_WINDOW_S)), n - 1)
        dt = max(t[b] - t[a], 1e-6)
        rows.append({"frame_idx": f, "yaw_rate_deg_s": float(np.degrees(heading[b] - heading[a]) / dt),
                     "speed_m_s": float(np.linalg.norm(position[b] - position[a]) / dt)})
    print(f"  {json_path.parent.name}: camera down vector . world z = {float(np.mean(down[:, 2])):+.3f} (z-up world: ~ -1)")
    return pd.DataFrame(rows)


def select(name: str, candidates: set[tuple[str, int]], clip_json: dict[str, Path], camera: str) -> list[dict]:
    frames = []
    for clip in sorted({c for c, _ in candidates}):
        df = motion(clip_json[clip], camera, sorted(f for c, f in candidates if c == clip))
        df["clip"] = clip
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    turn = df.loc[df["yaw_rate_deg_s"].abs().idxmax()]
    moving = df[df["speed_m_s"] >= df["speed_m_s"].median()]
    straight = moving.loc[moving["yaw_rate_deg_s"].abs().idxmin()]
    out = []
    for scenario, row in (("straight", straight), ("turn", turn)):
        out.append({"dataset": name, "scenario": scenario, "clip": row["clip"], "json": str(clip_json[row["clip"]]),
                    "camera": camera, "frame_idx": int(row["frame_idx"]),
                    "yaw_rate_deg_s": round(float(row["yaw_rate_deg_s"]), 2), "speed_m_s": round(float(row["speed_m_s"]), 2),
                    "n_candidates": len(df)})
    return out


def main() -> None:
    lp = keys(OUT / "full_bag_eval" / "instant_pafront_heldout" / "per_frame.csv", "camera_front")
    starts = [0, 30, 60, 90, 120, 150, 180, 210, 240, 270, 300]
    name = lambda s, i: f"longpath30_{i}" if s == 0 else f"longpath_{s}s_{i}"  # noqa: E731
    for s in starts:
        for init in ("instant", "lidar"):
            k = keys(OUT / f"heldout_{name(s, init)}" / "eval" / "pa-front" / "per_frame.csv", "camera_front")
            lp = {x for x in lp if x[0] != f"LongPath8mpsFinal_0_{s}s+30"} | (k & {x for x in lp if x[0] == f"LongPath8mpsFinal_0_{s}s+30"})
    lp_json = {f"LongPath8mpsFinal_0_{s}s+30": WORK / f"ncore-input/LongPath8mpsFinal_0_{s}s+30/LongPath8mpsFinal_0.json" for s in starts}

    nv_cam = "camera_front_wide_120fov"
    nv = keys(OUT / "heldout_nvidia_demo_instant" / "eval" / "instant_feedforward" / "per_frame.csv", nv_cam)
    for init in ("instant", "lidar"):
        nv &= keys(OUT / f"heldout_nvidia_demo_{init}" / "eval" / "pa-front" / "per_frame.csv", nv_cam)
    nv_json = {NVIDIA_CLIP.name: NVIDIA_CLIP / "pai_000da9de-0ee5-465a-9a2d-e7e91d3016bb.json"}

    chosen = select("NVIDIA", nv, nv_json, nv_cam) + select("LongPath", lp, lp_json, "camera_front")
    for c in chosen:
        print(c)
    (OUT / "full_bag_eval" / "figure_frames.json").write_text(json.dumps(chosen, indent=2))


if __name__ == "__main__":
    main()
