import tarfile, json, math
t = tarfile.open('instant-nurec/demo_clip/clips/000da9de-0ee5-465a-9a2d-e7e91d3016bb/pai_000da9de-0ee5-465a-9a2d-e7e91d3016bb.ncore4.zarr.itar')
for n in t.getnames():
    if n.startswith('intrinsics/default/') and n.endswith('.zattrs') and n.count('/') == 4:
        d = json.loads(t.extractfile(n).read())
        p = d.get('camera_model_parameters') or d.get('lidar_model_parameters') or {}
        if 'resolution' in p:
            print(n.split('/')[3], p['resolution'], 'max_angle %.1f deg' % math.degrees(p.get('max_angle', 0)), 'pp', [round(x, 1) for x in p['principal_point']], 'poly', [round(x, 6) for x in p.get('pixeldist_to_angle_poly', [])[:4]])
        elif p:
            print(n.split('/')[3], 'rows', len(p.get('row_elevations_rad', [])), 'cols', len(p.get('column_azimuths_rad', [])), 'elev deg %.1f..%.1f' % (math.degrees(min(p['row_elevations_rad'])), math.degrees(max(p['row_elevations_rad']))) if p.get('row_elevations_rad') else '')
