#!/usr/bin/env python3
"""Print the Hydra override that moves a recorded camera to a novel viewpoint.

Usage: novel_view.py <scene.usdz> <camera_id> <dx> <dy> <dz>

Reads the camera's recorded mounting (T_sensor_rig) from the scene's
rig_trajectories.json and offsets its position by (dx, dy, dz) meters in the
rig frame (x forward, y left, z up), keeping its orientation and recorded
intrinsics. The result is a runtime.extra_cameras override for the AlpaSim
wizard; rig_to_camera takes the same camera-to-rig pose as T_sensor_rig (a
forward-facing camera's rotation_xyzw is (-0.5, 0.5, -0.5, 0.5)).
"""

import json
import math
import sys
import zipfile


def rotation_to_xyzw(r):
    # Shepperd's method: branch on the largest of w, x, y, z for stability
    trace = r[0][0] + r[1][1] + r[2][2]
    if trace > 0:
        s = 2 * math.sqrt(1 + trace)
        return ((r[2][1] - r[1][2]) / s, (r[0][2] - r[2][0]) / s, (r[1][0] - r[0][1]) / s, s / 4)
    if r[0][0] > r[1][1] and r[0][0] > r[2][2]:
        s = 2 * math.sqrt(1 + r[0][0] - r[1][1] - r[2][2])
        return (s / 4, (r[0][1] + r[1][0]) / s, (r[0][2] + r[2][0]) / s, (r[2][1] - r[1][2]) / s)
    if r[1][1] > r[2][2]:
        s = 2 * math.sqrt(1 + r[1][1] - r[0][0] - r[2][2])
        return ((r[0][1] + r[1][0]) / s, s / 4, (r[1][2] + r[2][1]) / s, (r[0][2] - r[2][0]) / s)
    s = 2 * math.sqrt(1 + r[2][2] - r[0][0] - r[1][1])
    return ((r[0][2] + r[2][0]) / s, (r[1][2] + r[2][1]) / s, s / 4, (r[1][0] - r[0][1]) / s)


def main(usdz_path: str, camera_id: str, dx: str, dy: str, dz: str) -> None:
    rig = json.loads(zipfile.ZipFile(usdz_path).read("rig_trajectories.json"))
    (calibration,) = [c for c in rig["camera_calibrations"].values() if c["logical_sensor_name"] == camera_id]
    t_sensor_rig = calibration["T_sensor_rig"]
    translation = [t_sensor_rig[i][3] + float(d) for i, d in enumerate((dx, dy, dz))]
    rotation = rotation_to_xyzw([row[:3] for row in t_sensor_rig[:3]])
    floats = lambda values: ",".join(f"{v:.9f}" for v in values)
    print(
        f"runtime.extra_cameras=[{{logical_id:{camera_id},rig_to_camera:"
        f"{{translation_m:[{floats(translation)}],rotation_xyzw:[{floats(rotation)}]}}}}]"
    )


if __name__ == "__main__":
    if len(sys.argv) != 6:
        sys.exit(__doc__)
    main(*sys.argv[1:])
