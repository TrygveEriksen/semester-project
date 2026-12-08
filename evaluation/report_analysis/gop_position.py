import json, glob, numpy as np, pandas as pd
rows = np.array(json.load(open('front_idr.json')), dtype=np.int64)
hdr, size, isidr = rows[:,0], rows[:,2], rows[:,3].astype(bool)
idr_idx = np.flatnonzero(isidr)
dfs = []
for p in sorted(glob.glob('/home/tryger/semester-project/nurec-output/heldout_longpath_*s_*/eval/pa-front/per_frame.csv')):
    d = pd.read_csv(p); d['run'] = p.split('/')[-4]; dfs.append(d)
d = pd.concat(dfs); d = d[d.camera_id == 'camera_front'].copy()
ts = d.timestamp_us.values
j = np.clip(np.searchsorted(hdr, ts), 1, len(hdr)-1); j = np.where(np.abs(hdr[j-1]-ts) < np.abs(hdr[j]-ts), j-1, j)
k = np.searchsorted(idr_idx, j, side='right') - 1
d['gop_pos'] = np.where(k >= 0, j - idr_idx[np.maximum(k,0)], -1)
d['kB'] = size[j] / 1e3
d = d[d.gop_pos >= 0]
d['dpsnr'] = d.psnr - d.groupby('run').psnr.transform('mean')
print(len(d), 'frames from', d.run.nunique(), 'runs; init:', d.run.str.extract(r'_(lidar|instant)$')[0].value_counts().to_dict())
bins = [0, 1, 11, 50, 100, 150, 200, 250]
d['bin'] = pd.cut(d.gop_pos, bins, right=False)
g = d.groupby('bin', observed=True).agg(n=('dpsnr','size'), dPSNR=('dpsnr','mean'), se=('dpsnr', lambda x: x.std()/np.sqrt(len(x))), frame_kB=('kB','mean'))
print(g.round(3).to_string())
r = np.corrcoef(d.gop_pos, d.dpsnr)[0,1]; slope = np.polyfit(d.gop_pos, d.dpsnr, 1)[0]
print('corr(gop_pos, dPSNR) = %.3f; slope = %.3f dB per 100 frames' % (r, slope*100))
