"""Synthesize an OpenDRIVE road along a NuRec scenario's recorded ego path.

NuRec USDZs trained with car2sim_6cam.yaml contain no map.xodr, but CARLA's
NurecScenario needs one: generate_opendrive_world() builds the only physical
ground the CARLA actors drive on. A bundled town (e.g. Town02) lies somewhere
unrelated to the scene, so once the example enables physics on the ego it
falls through the floor. Instead, build one wide road whose centerline and
elevation follow the (vertically filtered) ego trajectory, extended a bit
before the start and past the end.

No <geoReference> is written, so get_t_rig_enu_from_ecef() returns identity
and the road is expressed in the same scenario frame as the tracks. OpenDRIVE
is right-handed like the scenario frame; CARLA applies its y-flip to both.
"""

import math
from typing import List, Tuple

import numpy as np

SAMPLE_DT_US = 50_000       # trajectory sampling step
MIN_SEGMENT_M = 2.0         # minimum planView segment length
EXTEND_M = 30.0             # straight extension before start / after end
LANES_PER_SIDE = 3
LANE_WIDTH_M = 3.5


def _ego_polyline(ego_track) -> np.ndarray:
    t0, t1 = ego_track.timestamps[0], ego_track.timestamps[-1]
    pts = []
    for t in np.arange(t0, t1, SAMPLE_DT_US).tolist() + [t1]:
        m = ego_track.interpolate_pose_matrix(t)
        if m is not None:
            pts.append(m[:3, 3])
    pts = np.asarray(pts, dtype=float)

    # Resample by arc length so near-stationary stretches don't produce
    # degenerate zero-length geometries.
    kept = [pts[0]]
    for p in pts[1:]:
        if np.linalg.norm(p[:2] - kept[-1][:2]) >= MIN_SEGMENT_M:
            kept.append(p)
    if np.linalg.norm(pts[-1][:2] - kept[-1][:2]) > 0.1:
        kept.append(pts[-1])
    if len(kept) < 2:
        # Ego (almost) didn't move: lay a short straight road along its heading.
        m = ego_track.interpolate_pose_matrix(t0)
        fwd = m[:3, 0]
        kept = [pts[0], pts[0] + MIN_SEGMENT_M * fwd / max(np.linalg.norm(fwd[:2]), 1e-6)]
    poly = np.asarray(kept)

    def extend(a, b, length):
        d = b - a
        horiz = np.linalg.norm(d[:2])
        return b + d / horiz * length

    start = extend(poly[1], poly[0], EXTEND_M)
    end = extend(poly[-2], poly[-1], EXTEND_M)
    start[2], end[2] = poly[0][2], poly[-1][2]   # keep extensions level
    return np.vstack([start, poly, end])


def _lanes(side: str, ids: List[int]) -> str:
    lanes = "".join(
        f'<lane id="{i}" type="driving" level="false"><link/>'
        f'<width sOffset="0" a="{LANE_WIDTH_M}" b="0" c="0" d="0"/></lane>'
        for i in ids
    )
    return f"<{side}>{lanes}</{side}>"


def build_xodr(ego_track) -> Tuple[str, float]:
    """Return (xodr_xml, road_length_m) for a road following ego_track."""
    poly = _ego_polyline(ego_track)
    geoms, elevs = [], []
    s = 0.0
    for a, b in zip(poly[:-1], poly[1:]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = math.hypot(dx, dy)
        if length < 1e-3:
            continue
        hdg = math.atan2(dy, dx)
        geoms.append(
            f'<geometry s="{s:.6f}" x="{a[0]:.6f}" y="{a[1]:.6f}" hdg="{hdg:.9f}" '
            f'length="{length:.6f}"><line/></geometry>'
        )
        elevs.append(
            f'<elevation s="{s:.6f}" a="{a[2]:.6f}" b="{(b[2] - a[2]) / length:.9f}" c="0" d="0"/>'
        )
        s += length

    n = LANES_PER_SIDE
    xodr = (
        '<?xml version="1.0" standalone="yes"?>'
        '<OpenDRIVE><header revMajor="1" revMinor="4" name="nurec_ego_path" version="1.00"/>'
        f'<road name="ego_path" length="{s:.6f}" id="0" junction="-1"><link/>'
        f'<planView>{"".join(geoms)}</planView>'
        f'<elevationProfile>{"".join(elevs)}</elevationProfile>'
        "<lateralProfile/>"
        '<lanes><laneSection s="0">'
        + _lanes("left", list(range(n, 0, -1)))
        + '<center><lane id="0" type="none" level="false"><link/></lane></center>'
        + _lanes("right", list(range(-1, -n - 1, -1)))
        + "</laneSection></lanes></road></OpenDRIVE>"
    )
    return xodr, s
