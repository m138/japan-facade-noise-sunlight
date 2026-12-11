# Data for the 3D view (docs/3d.html): every building in four districts of about 3 km x 3 km, with the
# footprint and the values by façade orientation (8) and height (9) from the Zenodo tables; one file per district.
# usage: python web_blocks3d.py TABLE_DIR OUT_DIR
import sys, os, json, numpy as np, pandas as pd, shapely
D, OUT = sys.argv[1], sys.argv[2]
HW = 1500   # half width (m)
# name, table, centre lon, centre lat
AREAS = [('Tokyo: residential area around 35.711° N, 139.724° E', 'tokyo23', 139.724280, 35.711121),
         ('Tokyo: west side of Shinjuku station', 'tokyo23', 139.6935, 35.6905),
         ('Osaka: Umeda', 'osaka', 135.4960, 34.7025),
         ('Osaka: Namba', 'osaka', 135.5010, 34.6655)]
def table(path, fmt, gids, scale):
    cols = [fmt.format(k=k, j=j) for k in range(1, 9) for j in range(9)]
    T = pd.read_parquet(path, filters=[('gid', 'in', gids)])
    T = T.drop_duplicates('gid').set_index('gid').reindex(columns=cols)
    A = np.rint(T.to_numpy(dtype='float64') * scale); A[np.isnan(A)] = -1
    return {g: a.astype(int).tolist() for g, a in zip(T.index, A)}
index = []
os.makedirs(OUT, exist_ok=True)
for i, (name, c, lon, lat) in enumerate(AREAS):
    kx = 111320 * np.cos(np.radians(lat)); ky = 110940
    x0, x1, y0, y1 = lon - HW / kx, lon + HW / kx, lat - HW / ky, lat + HW / ky
    B = pd.read_parquet(f'{D}/{c}_bldg.parquet', columns=['gid', 'lon', 'lat', 'height', 'wkb'], filters=[('lon', '>=', x0), ('lon', '<', x1), ('lat', '>=', y0), ('lat', '<', y1)]).drop_duplicates('gid')
    g = list(B.gid)
    H = table(f'{D}/{c}_bldgH.parquet', 'L1_dir{k}_h{j}', g, 10); S = table(f'{D}/{c}_sunJ.parquet', 'sun_d{k}_h{j}', g, 60)
    bl = []
    for gid, h, w in zip(B.gid, B.height, B.wkb):
        geom = shapely.from_wkb(w)
        if geom is None or geom.is_empty: continue
        polys = [p for p in getattr(geom, 'geoms', [geom]) if p.geom_type == 'Polygon']
        if not polys: continue
        p = max(polys, key=lambda q: q.area); p = shapely.geometry.polygon.orient(p.simplify(0.000003), 1.0)
        xy = np.asarray(p.exterior.coords)[:-1]
        # compact form: coordinates in 1e-6 degrees from the south-west corner; noise in 0.1 dB; sunlight in minutes (rounded); -1 = no value
        rec = [[int(round((a - x0) * 1e6)) for a, b in xy] + [int(round((b - y0) * 1e6)) for a, b in xy], round(float(h), 1), H.get(gid, []), S.get(gid, [])]
        bl.append(rec)
    a = {'name': name, 'city': c, 'south': y0, 'west': x0, 'north': y1, 'east': x1}
    index.append(a)
    f = os.path.join(OUT, f'area{i}.js')
    open(f, 'w', encoding='utf-8').write(f'D3[{i}] = ' + json.dumps(dict(a, b=bl), separators=(',', ':')) + ';\n')
    print(name, len(bl), 'noise', sum(len(b[2]) > 0 for b in bl), 'sun', sum(len(b[3]) > 0 for b in bl), os.path.getsize(f) // 1024, 'kB', flush=True)
open(os.path.join(OUT, 'index.js'), 'w', encoding='utf-8').write('const D3 = []; const D3_AREAS = ' + json.dumps(index, separators=(',', ':')) + ';\n')
