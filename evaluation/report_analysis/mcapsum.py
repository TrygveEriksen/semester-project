import struct, sys
P = sys.argv[1]
f = open(P, 'rb')
f.seek(-8-29, 2)
op, ln = struct.unpack('<BQ', f.read(9))
assert op == 0x02, op
summary_start, summary_offset_start, crc = struct.unpack('<QQI', f.read(20))
f.seek(summary_start)
end = summary_offset_start or (f.seek(0,2) - 8 - 29)
f.seek(summary_start)
def s(b, o):
    n = struct.unpack_from('<I', b, o)[0]; return b[o+4:o+4+n].decode(), o+4+n
chans, schemas, stats, chunk_comp = {}, {}, None, {}
nchunks = 0
while f.tell() < end:
    op, ln = struct.unpack('<BQ', f.read(9)); b = f.read(ln)
    if op == 0x03:
        sid = struct.unpack_from('<H', b, 0)[0]; name, o = s(b, 2); schemas[sid] = name
    elif op == 0x04:
        cid, sid = struct.unpack_from('<HH', b, 0); topic, o = s(b, 4); enc, o = s(b, o); chans[cid] = (topic, sid, enc)
    elif op == 0x0B:
        mc, sc, cc, ac, mdc, chc, st, et = struct.unpack_from('<QHIIIIQQ', b, 0)
        o = 8+2+4*4+16; n = struct.unpack_from('<I', b, o)[0]; o += 4
        counts = {}
        for _ in range(n // 10):
            cid, c = struct.unpack_from('<HQ', b, o); o += 10; counts[cid] = c
        stats = (mc, st, et, counts)
    elif op == 0x08:
        nchunks += 1
        # compression string is after: start,end,chunk_start,chunk_length, msg index offsets map, msg index len, compression, compressed size, uncompressed size
        o = 32; mlen = struct.unpack_from('<I', b, o)[0]; o += 4 + mlen + 8
        comp, o = s(b, o); chunk_comp[comp] = chunk_comp.get(comp, 0) + 1
mc, st, et, counts = stats
dur = (et - st) / 1e9
print(f"duration {dur:.1f}s, messages {mc}, chunks {nchunks}, compression {chunk_comp}")
for cid, (t, sid, enc) in sorted(chans.items(), key=lambda x: x[1][0]):
    c = counts.get(cid, 0)
    print(f"{t:55s} {schemas.get(sid,'?'):40s} {c:7d} msgs  {c/dur:6.1f} Hz")
