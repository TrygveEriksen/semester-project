import sys, glob
import numpy as np, yaml
sys.path.insert(0, "/home/tryger/semester-project/ros2ncore")
from camera_timing import load_sequence
W = "/home/tryger/semester-project"
rows = []
for s in [0,30,60,90,120,150,180,210,240,270,300]:
    name = "longpath30_lidar" if s == 0 else f"longpath_{s}s_lidar"
    m = yaml.safe_load(open(glob.glob(f"{W}/nurec-output/heldout_{name}/val/*/val/metrics.yaml")[0]))
    cams = list(m["metrics"]["per_sequence"].values())[0]["per_camera"]
    ts, vals = [], []
    for c, d in cams.items():
        for e in d["test/psnr"]:
            ts.append(e["timestamp_us_end"]); vals.append(e["value"])
    ts = np.array(ts, dtype=np.int64); vals = np.array(vals)
    pg = load_sequence(f"{W}/ncore-input/LongPath8mpsFinal_0_{s}s+30/LongPath8mpsFinal_0.json").pose_graph
    P0 = pg.evaluate_poses("rig", "world", (ts - 100_000).astype(np.uint64))
    P1 = pg.evaluate_poses("rig", "world", (ts + 100_000).astype(np.uint64))
    d = np.arctan2(P1[:, 1, 0], P1[:, 0, 0]) - np.arctan2(P0[:, 1, 0], P0[:, 0, 0])
    yr = np.abs(np.degrees(np.angle(np.exp(1j * d))) / 0.2)
    spd = np.linalg.norm(P1[:, :3, 3] - P0[:, :3, 3], axis=1) / 0.2
    turn = yr > 8
    rows.append((s, vals.mean(), turn.mean(), yr.mean(), spd.mean(), vals[~turn].mean(), vals[turn].mean() if turn.any() else np.nan))
print(f"{'clip':>5} {'psnr':>6} {'%turn>8':>8} {'mean|yaw|':>9} {'speed':>6} {'straight':>8} {'turning':>8}")
for r in rows: print(f"{r[0]:>5} {r[1]:6.2f} {100*r[2]:7.0f}% {r[3]:9.1f} {r[4]:6.1f} {r[5]:8.2f} {r[6]:8.2f}")
a = np.array(rows)
print("corr(psnr, %turn) =", round(np.corrcoef(a[:,1], a[:,2])[0,1], 2), " corr(psnr, speed) =", round(np.corrcoef(a[:,1], a[:,4])[0,1], 2))
