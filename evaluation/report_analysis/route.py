import struct, math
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
want = {c: t for c, t in chans.items() if t in ('/gnss/fix', '/gnss/gyro')}
fix, gyro = [], []
for st_, et, cs, cl in sorted(cidx, key=lambda x: x[2]):
    f.seek(cs); op, ln = struct.unpack('<BQ', f.read(9)); b = f.read(ln)
    o = 28; comp, o = s(b, o); rl = struct.unpack_from('<Q', b, o)[0]; o += 8
    r = memoryview(b)[o:o+rl]; p = 0
    while p < len(r):
        rop, rln = struct.unpack_from('<BQ', r, p); p += 9
        if rop == 0x05:
            cid = struct.unpack_from('<H', r, p)[0]
            if cid in want:
                lt = (struct.unpack_from('<Q', r, p+6)[0] - t0) / 1e9; d = bytes(r[p+22:p+rln])
                q = 12; n = struct.unpack_from('<I', d, q)[0]; q += 4 + n
                if want[cid] == '/gnss/fix':
                    q = 4 + ((q - 4 + 7) & ~7) + 0; q += 0
                    # status int8 + service uint16, then align 8
                    q2 = q; q2 += 1; q2 = 4 + ((q2 - 4 + 1) & ~1); q2 += 2; q2 = 4 + ((q2 - 4 + 7) & ~7)
                    lat, lon, alt = struct.unpack_from('<ddd', d, q2); fix.append((lt, lat, lon))
                else:
                    q = 4 + ((q - 4 + 7) & ~7); gx, gy, gz = struct.unpack_from('<ddd', d, q); gyro.append((lt, gz))
        p += rln
R = 6371000
def xy(lat, lon): return (math.radians(lon - fix[0][2]) * R * math.cos(math.radians(fix[0][1])), math.radians(lat - fix[0][1]) * R)
pts = [xy(la, lo) for _, la, lo in fix]
xs, ys = [p[0] for p in pts], [p[1] for p in pts]
print('start-end distance %.0f m; extent %.0f x %.0f m' % (math.dist(pts[0], pts[-1]), max(xs)-min(xs), max(ys)-min(ys)))
g = [abs(math.degrees(z)) for t, z in gyro if 2 < t < 330]
print('yaw rate: p50 %.1f, p90 %.1f, max %.1f deg/s; fraction > 10 deg/s %.2f' % (sorted(g)[len(g)//2], sorted(g)[int(.9*len(g))], max(g), sum(x > 10 for x in g)/len(g)))
tot = sum(math.degrees(z) * (t2 - t1) for (t1, z), (t2, _) in zip(gyro, gyro[1:]) if 2 < t1 < 330)
print('net heading change %.0f deg; total abs %.0f deg' % (tot, sum(abs(math.degrees(z)) * (t2 - t1) for (t1, z), (t2, _) in zip(gyro, gyro[1:]) if 2 < t1 < 330)))
# turns: segments with |yaw rate| > 10 deg/s lasting > 1 s
turns, cur = [], None
for t, z in gyro:
    if abs(math.degrees(z)) > 10:
        cur = cur or [t, t]; cur[1] = t
    elif cur:
        if cur[1] - cur[0] > 1: turns.append(tuple(round(x) for x in cur))
        cur = None
print('turns (>10 deg/s for >1 s):', len(turns), turns)
