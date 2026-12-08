#!/bin/bash
ffprobe -v error -show_entries stream=codec_name,profile,level,width,height,pix_fmt,has_b_frames,color_range,refs -of default=nw=1 front.h264; ffprobe -v error -select_streams v -show_entries frame=pict_type,key_frame,pkt_size -of csv=p=0 front.h264 > front_frames.csv; python3 - <<'EOF'
import csv
rows=[r for r in csv.reader(open('front_frames.csv'))]
types=''.join(r[2] if len(r)>2 else '?' for r in rows)
print(len(rows),'frames; type counts', {t:types.count(t) for t in set(types)})
idx=[i for i,t in enumerate(types) if t=='I']
print('I-frame positions (first 10):', idx[:10], ' GOP lengths:', sorted(set(b-a for a,b in zip(idx,idx[1:]))))
import statistics as st
for t in 'IP':
    s=[int(r[1]) for r in rows if r[2]==t]
    if s: print(t, 'mean size %.0f kB'%(st.mean(s)/1e3))
print(types[:120])
EOF
