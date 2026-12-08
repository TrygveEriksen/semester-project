#!/bin/bash
# usage: codec_floor.sh <frames_dir> <bitrate>
d=$1; br=$2; out=${d}_${br}.mp4
ffmpeg -v error -y -framerate 30 -i $d/%05d.jpg -c:v libx264 -preset veryfast -bf 0 -g 250 -keyint_min 250 -sc_threshold 0 \
  -b:v $br -maxrate $br -bufsize $br -pix_fmt yuv420p $out
for scale in full small; do
  if [ $scale = full ]; then f=""; else f="scale=784:448:flags=area,"; fi
  ffmpeg -v error -framerate 30 -i $d/%05d.jpg -i $out -lavfi "[0:v]${f}format=gbrp[a];[1:v]${f}format=gbrp[b];[a][b]psnr=stats_file=${out%.mp4}_$scale.log" -f null -
  python3 -c "
import re,statistics as s
v=[float(re.search(r'psnr_avg:(\S+)',l).group(1)) for l in open('${out%.mp4}_$scale.log')]
print('$d $br $scale: mean per-frame RGB PSNR %.2f dB (min %.2f)' % (s.mean(v), min(v)))"
done
