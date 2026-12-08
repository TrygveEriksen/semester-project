import json
for n in ['lidar_top', 'lidar_side']:
    b = open(f'msg_{n}_metadata_0.bin','rb').read()
    s = b[8:].decode(errors='replace').rstrip('\x00')
    d = json.loads(s)
    def find(d, keys, path=''):
        if isinstance(d, dict):
            for k, v in d.items():
                if k in keys: print(f'  {path}{k}: {v if not isinstance(v, list) or len(v) < 8 else (min(v), max(v), len(v))}')
                find(v, keys, path + k + '.')
    print(n)
    find(d, {'prod_line','prod_pn','build_rev','lidar_mode','columns_per_frame','pixels_per_column','udp_profile_lidar','beam_altitude_angles','lidar_origin_to_beam_origin_mm','azimuth_window','timestamp_mode','prod_sn','image_rev'})
