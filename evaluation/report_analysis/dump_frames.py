import tarfile, re, os
def dump(p, cam, d):
    os.makedirs(d, exist_ok=True); t = tarfile.open(p)
    ims = [m for m in t.getmembers() if m.isfile() and re.search(cam + r'/frames/\d+/image/0$', m.name)]
    ims.sort(key=lambda m: int(m.name.split('/frames/')[1].split('/')[0]))
    for i, m in enumerate(ims): open(f'{d}/{i:05d}.jpg', 'wb').write(t.extractfile(m).read())
    print(d, len(ims))
dump('/home/tryger/semester-project/instant-nurec/demo_clip/clips/000da9de-0ee5-465a-9a2d-e7e91d3016bb/pai_000da9de-0ee5-465a-9a2d-e7e91d3016bb.ncore4-camera_front_wide_120fov.zarr.itar', 'camera_front_wide_120fov', 'nv_frames')
dump('/home/tryger/semester-project/ncore-input/LongPath8mpsFinal_0_120s+30/LongPath8mpsFinal_0.ncore4.zarr.itar', 'cameras/camera_front', 'lp_frames')
