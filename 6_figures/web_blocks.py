# Data for the building-level view of the interactive map (docs/): every building in a few districts, with
# the footprint and the values by façade orientation (8) and height (9) from the Zenodo tables.
# usage: python web_blocks.py TABLE_DIR OUT_JS
import sys, os, json, numpy as np, pandas as pd, shapely
D, OUT = sys.argv[1], sys.argv[2]
# name, table, centre lon, centre lat, half width (m)
AREAS = [('Tokyo: residential area around 35.711° N, 139.724° E', 'tokyo23', 139.724280, 35.711121, 600),
         ('Tokyo: west side of Shinjuku station', 'tokyo23', 139.6935, 35.6905, 600),
         ('Osaka: Umeda', 'osaka', 135.4960, 34.7025, 600),
         ('Osaka: Namba', 'osaka', 135.5010, 34.6655, 600)]
out = []
for name, c, lon, lat, hw in AREAS:
    kx = 111320 * np.cos(np.radians(lat)); ky = 110940
    x0, x1, y0, y1 = lon - hw / kx, lon + hw / kx, lat - hw / ky, lat + hw / ky
    B = pd.read_parquet(f'{D}/{c}_bldg.parquet', columns=['gid', 'lon', 'lat', 'height', 'wkb'], filters=[('lon', '>=', x0), ('lon', '<', x1), ('lat', '>=', y0), ('lat', '<', y1)]).drop_duplicates('gid')
    H = pd.read_parquet(f'{D}/{c}_bldgH.parquet', filters=[('gid', 'in', list(B.gid))])
    S = pd.read_parquet(f'{D}/{c}_sunJ.parquet', filters=[('gid', 'in', list(B.gid))])
    H = H.set_index('gid'); S = S.set_index('gid')
    bl = []
    for gid, h, w in zip(B.gid, B.height, B.wkb):
        g = shapely.from_wkb(w)
        if g is None or g.is_empty: continue
        polys = [p for p in getattr(g, 'geoms', [g]) if p.geom_type == 'Polygon']
        if not polys: continue
        p = max(polys, key=lambda q: q.area); p = shapely.geometry.polygon.orient(p.simplify(0.000003), 1.0)
        xy = np.asarray(p.exterior.coords)[:-1]
        # compact form: coordinates in 1e-6 degrees from the south-west corner; noise in 0.1 dB; sunlight in minutes (rounded); -1 = no value
        rec = [[int(round((a - x0) * 1e6)) for a, b in xy] + [int(round((b - y0) * 1e6)) for a, b in xy], round(float(h), 1)]
        def flat(T, fmt, scale):
            if gid not in T.index: return []
            r = T.loc[gid]; return [(-1 if (fmt.format(k=k, j=j) not in r.index or pd.isna(r[fmt.format(k=k, j=j)])) else int(round(float(r[fmt.format(k=k, j=j)]) * scale))) for k in range(1, 9) for j in range(9)]
        rec += [flat(H, 'L1_dir{k}_h{j}', 10), flat(S, 'sun_d{k}_h{j}', 60)]
        bl.append(rec)
    out.append({'name': name, 'city': c, 'south': y0, 'west': x0, 'north': y1, 'east': x1, 'b': bl})
    print(name, len(bl), 'noise', sum(len(b[2]) > 0 for b in bl), 'sun', sum(len(b[3]) > 0 for b in bl), flush=True)
open(OUT, 'w', encoding='utf-8').write('const BLOCKS = ' + json.dumps(out, separators=(',', ':')) + ';\n')
print(OUT, os.path.getsize(OUT) // 1024, 'kB')
