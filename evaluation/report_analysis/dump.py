import struct, sys, json
P = '/home/tryger/semester-project/LongPath8mpsFinal_0.mcap'
want = set(sys.argv[1].split(','))
nmax = int(sys.argv[2]) if len(sys.argv) > 2 else 1
f = open(P, 'rb'); f.seek(-8-29, 2); f.read(9)
ss, so, _ = struct.unpack('<QQI', f.read(20))
def s(b, o):
    n = struct.unpack_from('<I', b, o)[0]; return bytes(b[o+4:o+4+n]), o+4+n
f.seek(ss); chans, schemas, cidx = {}, {}, []
while f.tell() < so:
    op, ln = struct.unpack('<BQ', f.read(9)); b = f.read(ln)
    if op == 0x03:
        sid = struct.unpack_from('<H', b, 0)[0]; name, o = s(b, 2); enc, o = s(b, o); data, o = s(b, o); schemas[sid] = (name.decode(), data.decode(errors='replace'))
    elif op == 0x04:
        cid, sid = struct.unpack_from('<HH', b, 0); t, _ = s(b, 4); chans[cid] = (t.decode(), sid)
    elif op == 0x08: cidx.append(struct.unpack_from('<QQQQ', b, 0))
ids = {c: t for c, (t, sid) in chans.items() if t in want}
for c, t in ids.items():
    open('schema_' + t.strip('/').replace('/', '_') + '.txt', 'w').write(schemas[chans[c][1]][0] + '\n' + schemas[chans[c][1]][1])
got = {t: 0 for t in want}
for st, et, cs, cl in sorted(cidx, key=lambda x: x[2]):
    if all(v >= nmax for v in got.values()): break
    f.seek(cs); op, ln = struct.unpack('<BQ', f.read(9)); b = f.read(ln)
    o = 28; comp, o = s(b, o); rl = struct.unpack_from('<Q', b, o)[0]; o += 8
    r = memoryview(b)[o:o+rl]; p = 0
    while p < len(r):
        rop, rln = struct.unpack_from('<BQ', r, p); p += 9
        if rop == 0x05:
            cid = struct.unpack_from('<H', r, p)[0]
            if cid in ids and got[ids[cid]] < nmax:
                t = ids[cid]; open(f"msg_{t.strip('/').replace('/', '_')}_{got[t]}.bin", 'wb').write(bytes(r[p+22:p+rln])); got[t] += 1
        p += rln
print(got)
