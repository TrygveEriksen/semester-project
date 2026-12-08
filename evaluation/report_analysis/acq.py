import struct, re, math, statistics as st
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
want = {c: t for c, t in chans.items() if t in ('/gnss/velocity', '/rosout', '/lateral_mpc/vref_mps', '/gnss/fix', '/enable_path_following')}
vel, logs, vref, fixst = [], [], [], []
for st_, et, cs, cl in sorted(cidx, key=lambda x: x[2]):
    f.seek(cs); op, ln = struct.unpack('<BQ', f.read(9)); b = f.read(ln)
    o = 28; comp, o = s(b, o); rl = struct.unpack_from('<Q', b, o)[0]; o += 8
    r = memoryview(b)[o:o+rl]; p = 0
    while p < len(r):
        rop, rln = struct.unpack_from('<BQ', r, p); p += 9
        if rop == 0x05:
            cid = struct.unpack_from('<H', r, p)[0]
            if cid in want:
                lt = (struct.unpack_from('<Q', r, p+6)[0] - t0) / 1e9; d = bytes(r[p+22:p+rln]); t = want[cid]
                if t == '/gnss/velocity':
                    q = 12; n = struct.unpack_from('<I', d, q)[0]; q += 4 + n; q = 4 + ((q - 4 + 7) & ~7)
                    vx, vy, vz = struct.unpack_from('<ddd', d, q); vel.append((lt, math.hypot(vx, vy)))
                elif t == '/rosout':
                    strs = [x.decode() for x in re.findall(rb'[\x20-\x7e]{6,}', d)]
                    if any('path_follower' in x for x in strs): logs.append((round(lt, 1), [x for x in strs if 'path_follower' not in x and '/' not in x][:1]))
                elif t == '/lateral_mpc/vref_mps': vref.append((lt, struct.unpack_from('<d', d, 4)[0]))
                elif t == '/gnss/fix':
                    q = 12; n = struct.unpack_from('<I', d, q)[0]; q += 4 + n; fixst.append(struct.unpack_from('<b', d, q)[0])
                elif t == '/enable_path_following': logs.append((round(lt, 1), ['enable_path_following=%d' % d[4]]))
        p += rln
for l in sorted(logs): print(l)
sp = [v for _, v in vel]
print('speed m/s: median %.2f, p95 %.2f, max %.2f' % (st.median(sp), sorted(sp)[int(.95*len(sp))], max(sp)))
moving = [v for v in sp if v > 1]; print('fraction of time moving (>1 m/s): %.2f; median when moving %.2f' % (len(moving)/len(sp), st.median(moving)))
print('vref values (m/s):', sorted({round(v, 1) for _, v in vref})[:10], 'max', max(v for _, v in vref) if vref else None)
from collections import Counter; print('fix status counts', Counter(fixst))
dist = sum(v * (t2 - t1) for (t1, v), (t2, _) in zip(vel, vel[1:])); print('distance %.0f m' % dist)
for a in range(0, 336, 30): seg = [v for t, v in vel if a <= t < a + 30]; print(f'{a:3d}-{a+30}s mean speed {st.mean(seg):.1f} m/s')
