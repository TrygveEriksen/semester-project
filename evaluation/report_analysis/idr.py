import struct, re, json
P = '/home/tryger/semester-project/LongPath8mpsFinal_0.mcap'
f = open(P, 'rb'); f.seek(-8-29, 2); f.read(9)
ss, so, _ = struct.unpack('<QQI', f.read(20))
def s(b, o):
    n = struct.unpack_from('<I', b, o)[0]; return b[o+4:o+4+n], o+4+n
f.seek(ss); chans, cidx = {}, []
while f.tell() < so:
    op, ln = struct.unpack('<BQ', f.read(9)); b = f.read(ln)
    if op == 0x04:
        cid = struct.unpack_from('<H', b, 0)[0]; t, _ = s(b, 4); chans[cid] = t.decode()
    elif op == 0x08: cidx.append(struct.unpack_from('<QQQQ', b, 0))
front = [c for c, t in chans.items() if t == '/cameras/front/image_compressed'][0]
rows = []
sc = re.compile(rb'\x00\x00\x01(.)', re.S)
for st, et, cs, cl in sorted(cidx, key=lambda x: x[2]):
    f.seek(cs); op, ln = struct.unpack('<BQ', f.read(9)); b = f.read(ln)
    o = 28; comp, o = s(b, o); rl = struct.unpack_from('<Q', b, o)[0]; o += 8
    r = memoryview(b)[o:o+rl]; p = 0
    while p < len(r):
        rop, rln = struct.unpack_from('<BQ', r, p); p += 9
        if rop == 0x05 and struct.unpack_from('<H', r, p)[0] == front:
            lt = struct.unpack_from('<Q', r, p+6)[0]
            d = r[p+22:p+rln]; sec, nsec = struct.unpack_from('<iI', d, 4); q = 12
            n = struct.unpack_from('<I', d, q)[0]; q += 4 + n; q = 4 + ((q - 4 + 3) & ~3)
            n = struct.unpack_from('<I', d, q)[0]; q += 4
            data = bytes(d[q:q+min(n, 4096)])
            nals = {m.group(1)[0] & 0x1f for m in sc.finditer(data)}
            rows.append((sec*10**6 + nsec//1000, lt//1000, n, 5 in nals))
        p += rln
rows.sort()
json.dump(rows, open('front_idr.json', 'w'))
idr = [i for i, r in enumerate(rows) if r[3]]
print(len(rows), 'front frames,', len(idr), 'IDR; spacing', sorted(set(b - a for a, b in zip(idr, idr[1:]))))
