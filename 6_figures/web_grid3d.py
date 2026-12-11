# Heights for the zoomed-out 3D view (docs/3d.html): about 100-m grid cells of the seven cities (the cells of web_grid.py),
# raised to the footprint-area-weighted mean height of the buildings whose centroid is in the cell, with the median over the buildings of
# winter-solstice direct sunlight on the sunniest façade at 4 m (the 1.5-m value for a building lower than that), as the buildings are colored in the 3D view.
# usage: python web_grid3d.py TABLE_DIR OUT_JS
# Encoded in an RGB PNG per city with the same extent as in grid_data.js: R height in m (up to 255; 0 = no building), G sunlight (h = (v - 1) / 30; 0 = no value).
import sys, os, io, base64, json, numpy as np, pandas as pd, shapely
from PIL import Image
D, OUT = sys.argv[1], sys.argv[2]
DLAT, DLON = 0.0009, 0.001125
CITIES = ['sapporo', 'sendai', 'tokyo23', 'nagoya', 'osaka', 'hiroshima', 'fukuoka']
res = {}
for c in CITIES:
    d = pd.read_parquet(f'{D}/{c}_bldg.parquet', columns=['gid', 'lon', 'lat', 'height', 'wkb']).drop_duplicates('gid')
    kx = 111320 * np.cos(np.radians(d.lat.mean())); d['area'] = shapely.area(shapely.from_wkb(d.wkb.values)) * kx * 110940   # footprint area (m²)
    d['iy'] = np.floor(d.lat / DLAT).astype(int); d['ix'] = np.floor(d.lon / DLON).astype(int)
    d['ha'] = d.height * d.area
    S = pd.read_parquet(f'{D}/{c}_sunJ.parquet', columns=['gid'] + [f'sun_d{k}_h{j}' for k in range(1, 9) for j in (0, 1)]).drop_duplicates('gid')
    S['sunmax'] = np.nanmax(np.column_stack([S[f'sun_d{k}_h1'].fillna(S[f'sun_d{k}_h0']) for k in range(1, 9)]), axis=1)
    d = d.merge(S[['gid', 'sunmax']], on='gid', how='left')
    g = d.groupby(['iy', 'ix']).agg(ha=('ha', 'sum'), a=('area', 'sum'), sun=('sunmax', 'median')).reset_index(); g['h'] = g.ha / g.a
    y0, y1, x0, x1 = g.iy.min(), g.iy.max(), g.ix.min(), g.ix.max(); h, w = y1 - y0 + 1, x1 - x0 + 1
    A = np.zeros((h, w, 3), np.uint8); r = (y1 - g.iy).values; q = (g.ix - x0).values
    A[r, q, 0] = np.clip(np.round(g.h.fillna(1)), 1, 255)
    A[r, q, 1] = np.where(g.sun.notna(), np.clip(np.round(g.sun.fillna(0) * 30) + 1, 1, 255), 0)
    b = io.BytesIO(); Image.fromarray(A, 'RGB').save(b, 'PNG', optimize=True)
    res[c] = {'png': base64.b64encode(b.getvalue()).decode(), 'south': float(y0 * DLAT), 'north': float((y1 + 1) * DLAT), 'west': float(x0 * DLON), 'east': float((x1 + 1) * DLON)}
    print(c, 'cells', len(g), 'px', w, h, 'kB', len(b.getvalue()) // 1024, 'max h', round(g.h.max(), 1), flush=True)
open(OUT, 'w', encoding='utf-8').write('const GRID3D = ' + json.dumps(res, separators=(',', ':')) + ';\n')
print('written', OUT, os.path.getsize(OUT) // 1024, 'kB')
