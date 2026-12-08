import struct, math, numpy as np
P = '/home/tryger/semester-project/LongPath8mpsFinal_0.mcap'
f = open(P, 'rb'); f.seek(-8-29, 2); f.read(9)
ss, so, _ = struct.unpack('<QQI', f.read(20))
def s(b, o):
    n = struct.unpack_from('<I', b, o)[0]; return bytes(b[o+4:o+4+n]), o+4+n
f.seek(ss); chans, cidx, t0 = {}, [], None
while f.tell() < so:
    op, ln = struct.unpack('<BQ', f.read(9)); b = f.read(ln)
    if op == 0x04:
        cid = struct.unpack_from('<H', b, 0)[0]; t, _ = s(b, 4); chans[cid] = t.decode()
    elif op == 0x08: cidx.append(struct.unpack_from('<QQQQ', b, 0))
    elif op == 0x0B: t0 = struct.unpack_from('<QHIIIIQQ', b, 0)[6]
fixc = [c for c, t in chans.items() if t == '/gnss/fix'][0]
g = []
for st_, et, cs, cl in sorted(cidx, key=lambda x: x[2]):
    f.seek(cs); op, ln = struct.unpack('<BQ', f.read(9)); b = f.read(ln)
    o = 28; comp, o = s(b, o); rl = struct.unpack_from('<Q', b, o)[0]; o += 8
    r = memoryview(b)[o:o+rl]; p = 0
    while p < len(r):
        rop, rln = struct.unpack_from('<BQ', r, p); p += 9
        if rop == 0x05 and struct.unpack_from('<H', r, p)[0] == fixc:
            d = bytes(r[p+22:p+rln]); sec, nsec = struct.unpack_from('<iI', d, 4)
            q = 12; n = struct.unpack_from('<I', d, q)[0]; q += 4 + n
            q += 1; q = 4 + ((q - 4 + 1) & ~1); q += 2; q = 4 + ((q - 4 + 7) & ~7)
            lat, lon, alt = struct.unpack_from('<ddd', d, q); g.append((sec + nsec * 1e-9, lat, lon))
        p += rln
g = np.array(g); R = 6378137.0
lat0, lon0 = g[0, 1], g[0, 2]
gx = np.radians(g[:, 2] - lon0) * R * math.cos(math.radians(lat0)); gy = np.radians(g[:, 1] - lat0) * R
tg = g[:, 0] - 0.155
T = np.loadtxt('/home/tryger/semester-project/ncore-input/LongPath8mpsFinal_0.traj.tum', comments='#')
qx, qy, qz, qw = (np.interp(tg, T[:, 0], T[:, k]) for k in (4, 5, 6, 7))
yaw = np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
lx, ly = 0.315595, 0.001153   # base_link -> gps antenna (/tf_static)
ox = np.interp(tg, T[:, 0], T[:, 1]) + np.cos(yaw) * lx - np.sin(yaw) * ly
oy = np.interp(tg, T[:, 0], T[:, 2]) + np.sin(yaw) * lx + np.cos(yaw) * ly
ok = (tg > T[0, 0]) & (tg < T[-1, 0])
def fit(m):
    A = np.stack([ox[m], oy[m]], 1); B = np.stack([gx[m], gy[m]], 1)
    ca, cb = A.mean(0), B.mean(0); H = (A - ca).T @ (B - cb); U, S, Vt = np.linalg.svd(H)
    Rm = Vt.T @ U.T
    if np.linalg.det(Rm) < 0: Vt[-1] *= -1; Rm = Vt.T @ U.T
    res = (A - ca) @ Rm.T + cb - B; return math.sqrt((res ** 2).sum(1).mean()), np.abs(res).max()
print('whole bag: RMS %.2f m' % fit(ok)[0])
tb = t0 / 1e9
for a in range(0, 330, 30):
    m = ok & (tg >= tb + a) & (tg < tb + a + 30)
    rms, mx = fit(m); print(f'clip {a:3d}s: RMS {rms*100:.1f} cm (n={m.sum()})')
