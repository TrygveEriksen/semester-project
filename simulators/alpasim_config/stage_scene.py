#!/usr/bin/env python3
"""Copy a NuRec USDZ for AlpaSim, fixing up what AlpaSim can't load as is.

Usage: stage_scene.py <src.usdz> <dst.usdz>
(Needs numpy, e.g. ros2ncore's venv.)

1. ros2ncore stores each camera frame as the instant [t, t] (the bag has no
   exposure times), which NuRec and CARLA accept but AlpaSim's rig loader
   rejects ("end must be after start"). Give such frames a 1 us window
   [t, t + 1] in the copy's rig_trajectories.json.
2. Our training config writes no map, which AlpaSim needs for its offroad
   metric and the bird's-eye view in its eval videos. Add a map.xodr with a
   wide road along the recorded ego path, from the CARLA viewer's
   trajectory_xodr.py, shifted half a lane left so the path runs down the
   middle of the first right-hand (driving direction) lane rather than on the
   centre line, where any drift left would count as the oncoming lane. It is
   written in the T_rig_worlds frame with no
   <geoReference>, which (with our identity T_world_base) is the frame
   AlpaSim simulates in.
3. Scenes trained from NVIDIA's own NCore clips (unlike our ros2ncore scenes,
   which carry no object tracks) ship sequence_tracks.json with dynamic-object
   tracks whose first sample is a few tens of ms before the sequence start,
   i.e. a slightly negative tracks_timestamps_us. AlpaSim's scenario loader
   casts those to uint64 and overflows ("out of bounds for uint64"), so clamp
   every negative track timestamp to 0 in the copy. Each affected track has a
   single leading negative, so clamping keeps the timestamps monotonic.

The trained scene itself is left untouched. Every other member is copied
byte for byte. Members are re-aligned to 64 bytes, as the USDZ spec
requires, by padding each local header's extra field.
"""

import json
import os
import struct
import sys
import zipfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "nurec_viewer"))
from trajectory_xodr import LANE_WIDTH_M, build_xodr  # noqa: E402

RIG_JSON = "rig_trajectories.json"
TRACKS_JSON = "sequence_tracks.json"
MAP_XODR = "map.xodr"
USDZ_ALIGNMENT = 64
PADDING_EXTRA_ID = 0x1986  # the ID Pixar's usdzip uses for its alignment padding


class RigTrack:
    """The part of CARLA's ego track interface build_xodr uses, over T_rig_worlds,
    with every pose moved left_m to its left."""

    def __init__(self, trajectory: dict, left_m: float = 0.0):
        self.timestamps = trajectory["T_rig_world_timestamps_us"]
        self._poses = np.asarray(trajectory["T_rig_worlds"], dtype=float).copy()
        self._poses[:, :3, 3] += left_m * self._poses[:, :3, 1]  # rig y axis = left

    def interpolate_pose_matrix(self, t_us: float) -> np.ndarray:
        # Linear in translation, nearest in rotation: build_xodr samples the
        # path every 50 ms and only uses the heading if the ego never moves.
        i = int(np.clip(np.searchsorted(self.timestamps, t_us), 1, len(self.timestamps) - 1))
        t0, t1 = self.timestamps[i - 1], self.timestamps[i]
        a = (t_us - t0) / (t1 - t0) if t1 > t0 else 0.0
        pose = self._poses[i - 1] if a < 0.5 else self._poses[i]
        pose = pose.copy()
        pose[:3, 3] = (1 - a) * self._poses[i - 1][:3, 3] + a * self._poses[i][:3, 3]
        return pose


def fix_frame_windows(rig: dict) -> int:
    n_fixed = 0
    for trajectory in rig["rig_trajectories"]:
        for frames in trajectory["cameras_frame_timestamps_us"].values():
            for frame in frames:
                if frame[1] <= frame[0]:
                    frame[1] = frame[0] + 1
                    n_fixed += 1
    return n_fixed


def clamp_negative_track_timestamps(tracks: dict) -> int:
    """Clamp every negative entry in any *timestamps_us field to 0, in place."""
    n_fixed = 0

    def walk(obj):
        nonlocal n_fixed
        if isinstance(obj, dict):
            for key, value in obj.items():
                if key.endswith("timestamps_us"):
                    for arr in value:
                        for i, t in enumerate(arr):
                            if t < 0:
                                arr[i] = 0
                                n_fixed += 1
                else:
                    walk(value)
        elif isinstance(obj, list):
            for value in obj:
                walk(value)

    walk(tracks)
    return n_fixed


def write_aligned(dst: zipfile.ZipFile, info: zipfile.ZipInfo, data: bytes) -> None:
    # Local header: 30 fixed bytes + name + extra (4-byte header + padding)
    data_offset = dst.fp.tell() + 30 + len(info.filename.encode()) + 4
    padding = -data_offset % USDZ_ALIGNMENT
    info.extra = struct.pack("<HH", PADDING_EXTRA_ID, padding) + b"\0" * padding
    dst.writestr(info, data)


def main(src_path: str, dst_path: str) -> None:
    with zipfile.ZipFile(src_path) as src, zipfile.ZipFile(dst_path, "w") as dst:
        names = src.namelist()
        for info in src.infolist():
            data = src.read(info)
            if info.filename == RIG_JSON:
                rig = json.loads(data)
                n_fixed = fix_frame_windows(rig)
                print(f"{RIG_JSON}: gave {n_fixed} zero-length camera frames a 1 us window")
                data = json.dumps(rig).encode()
            elif info.filename == TRACKS_JSON:
                tracks = json.loads(data)
                n_fixed = clamp_negative_track_timestamps(tracks)
                print(f"{TRACKS_JSON}: clamped {n_fixed} negative track timestamps to 0")
                data = json.dumps(tracks).encode()
            out = zipfile.ZipInfo(info.filename, info.date_time)
            out.compress_type = info.compress_type
            out.external_attr = info.external_attr
            write_aligned(dst, out, data)

        if MAP_XODR not in names:
            (trajectory,) = rig["rig_trajectories"]
            xodr, length_m = build_xodr(RigTrack(trajectory, left_m=LANE_WIDTH_M / 2))
            print(f"{MAP_XODR}: added a {length_m:.0f} m road along the recorded ego path")
            out = zipfile.ZipInfo(MAP_XODR, src.getinfo(RIG_JSON).date_time)
            out.compress_type = zipfile.ZIP_STORED
            write_aligned(dst, out, xodr.encode())


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
