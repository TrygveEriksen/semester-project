import tarfile, statistics as st, re
def grab(p, cam_pat, outprefix, n=3):
    t = tarfile.open(p)
    ims = [m for m in t.getmembers() if m.isfile() and re.search(cam_pat + r'.*/frames/\d+/image/0$', m.name)]
    ims.sort(key=lambda m: int(m.name.split('/frames/')[1].split('/')[0]))
    sizes = [m.size for m in ims]
    print(p.split('/')[-1], cam_pat, len(ims), 'frames, mean %.0f kB' % (st.mean(sizes)/1e3))
    for i, m in enumerate(ims[len(ims)//2: len(ims)//2 + n]):
        b = t.extractfile(m).read()
        print('   magic', b[:4].hex(), m.name)
        open(f'{outprefix}{i}.bin', 'wb').write(b)
    # zarray meta
    za = [m for m in t.getmembers() if m.name.endswith('image/.zarray')][0]
    print('   ', t.extractfile(za).read().decode()[:400].replace('\n',' '))
grab('/home/tryger/semester-project/instant-nurec/demo_clip/clips/000da9de-0ee5-465a-9a2d-e7e91d3016bb/pai_000da9de-0ee5-465a-9a2d-e7e91d3016bb.ncore4-camera_front_wide_120fov.zarr.itar', 'camera_front_wide_120fov', 'nv')
grab('/home/tryger/semester-project/ncore-input/LongPath8mpsFinal_0_120s+30/LongPath8mpsFinal_0.ncore4.zarr.itar', 'camera_front', 'lp')
