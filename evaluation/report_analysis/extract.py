import struct, sys
P, t0, t1 = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
topics = sys.argv[4].split(',')
f = open(P, 'rb')
f.seek(-8-29, 2); f.read(9)
summary_start, summary_offset_start, _ = struct.unpack('<QQI', f.read(20))
end = summary_offset_start
def s(b, o):
    n = struct.unpack_from('<I', b, o)[0]; return b[o+4:o+4+n], o+4+n
f.seek(summary_start)
chans, cidx, stt = {}, [], None
while f.tell() < end:
    op, ln = struct.unpack('<BQ', f.read(9)); b = f.read(ln)
    if op == 0x04:
        cid = struct.unpack_from('<H', b, 0)[0]; topic, _ = s(b, 4); chans[cid] = topic.decode()
    elif op == 0x08:
        st, et, cs, cl = struct.unpack_from('<QQQQ', b, 0); cidx.append((st, et, cs, cl))
    elif op == 0x0B:
        stt = struct.unpack_from('<QHIIIIQQ', b, 0)[6]
want = {cid: t for cid, t in chans.items() if t in topics}
out = {t: open(t.strip('/').split('/')[1] + '.h264', 'wb') for t in topics}
sizes = {t: [] for t in topics}
lo, hi = stt + int(t0*1e9), stt + int(t1*1e9)
fmt = set()
for st, et, cs, cl in cidx:
    if et < lo or st > hi: continue
    f.seek(cs); op, ln = struct.unpack('<BQ', f.read(9)); b = f.read(ln)
    o = 8*3 + 4; comp, o = s(b, o); rl = struct.unpack_from('<Q', b, o)[0]; o += 8
    r = memoryview(b)[o:o+rl]; p = 0
    while p < len(r):
        rop, rln = struct.unpack_from('<BQ', r, p); p += 9
        if rop == 0x05:
            cid, seq, lt, pt = struct.unpack_from('<HIQQ', r, p)
            if cid in want and lo <= lt <= hi:
                d = r[p+22:p+rln]; q = 4 + 8
                n = struct.unpack_from('<I', d, q)[0]; q += 4 + n; q = 4 + ((q - 4 + 3) & ~3)
                n = struct.unpack_from('<I', d, q)[0]; q += 4
                data = bytes(d[q:q+n]); q += n; q = 4 + ((q - 4 + 3) & ~3)
                fm, _ = s(d, q); fmt.add(bytes(fm).rstrip(b'\0').decode())
                t = want[cid]; out[t].write(data); sizes[t].append((lt, len(data)))
        p += rln
print('formats', fmt)
for t, v in sizes.items():
    v.sort(); dur = (v[-1][0] - v[0][0]) / 1e9; tot = sum(x[1] for x in v)
    print(f"{t}: {len(v)} frames over {dur:.1f}s, {tot/1e6:.1f} MB, {tot*8/dur/1e6:.2f} Mbit/s, {tot*8/len(v)/(1920*1080):.4f} bits/pixel")
