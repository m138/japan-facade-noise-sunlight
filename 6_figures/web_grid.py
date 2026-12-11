# Data for the interactive map (docs/): about 100-m grid cells of the seven cities, from the Zenodo tables.
# usage: python web_grid.py TABLE_DIR OUT_JS
# Cell: 0.0009° of latitude × 0.001125° of longitude (about 100 m). Values per cell, from the buildings whose centroid is in the cell:
#  noise = median over buildings of the noisiest façade at 4 m (max1_h1, with screening);
#  sun   = median over buildings of winter-solstice direct sunlight on the south façade at 4 m (sun_d5_h1);
#  n     = number of buildings (up to 255).
# Encoded in an RGB PNG per city (R noise, G sun, B n; 0 = no value) and written as base64 in a JS file.
import sys, os, io, base64, json, numpy as np, pandas as pd
from PIL import Image
D, OUT = sys.argv[1], sys.argv[2]
DLAT, DLON = 0.0009, 0.001125
CITIES = [('sapporo', 'Sapporo'), ('sendai', 'Sendai'), ('tokyo23', 'Tokyo (23 wards)'), ('nagoya', 'Nagoya'), ('osaka', 'Osaka'), ('hiroshima', 'Hiroshima'), ('fukuoka', 'Fukuoka')]
res = {}
for c, name in CITIES:
    B = pd.read_parquet(f'{D}/{c}_bldg.parquet', columns=['gid', 'lon', 'lat']).drop_duplicates('gid')
    H = pd.read_parquet(f'{D}/{c}_bldgH.parquet', columns=['gid', 'max1_h1'])
    S = pd.read_parquet(f'{D}/{c}_sunJ.parquet', columns=['gid', 'sun_d5_h1'])
    d = B.merge(H, on='gid', how='left').merge(S, on='gid', how='left')
    d['iy'] = np.floor(d.lat / DLAT).astype(int); d['ix'] = np.floor(d.lon / DLON).astype(int)
    g = d.groupby(['iy', 'ix']).agg(noise=('max1_h1', 'median'), sun=('sun_d5_h1', 'median'), n=('gid', 'size')).reset_index()
    y0, y1, x0, x1 = g.iy.min(), g.iy.max(), g.ix.min(), g.ix.max(); h, w = y1 - y0 + 1, x1 - x0 + 1
    A = np.zeros((h, w, 3), np.uint8); r = (y1 - g.iy).values; q = (g.ix - x0).values
    A[r, q, 0] = np.where(g.noise.notna(), np.clip(np.round((g.noise.fillna(40) - 35) * 5), 1, 255), 0)     # dB = 35 + v / 5
    A[r, q, 1] = np.where(g.sun.notna(), np.clip(np.round(g.sun.fillna(0) * 30) + 1, 1, 255), 0)          # h = (v - 1) / 30
    A[r, q, 2] = np.clip(g.n, 1, 255)
    b = io.BytesIO(); Image.fromarray(A, 'RGB').save(b, 'PNG', optimize=True)
    res[c] = {'name': name, 'png': base64.b64encode(b.getvalue()).decode(), 'south': float(y0 * DLAT), 'north': float((y1 + 1) * DLAT), 'west': float(x0 * DLON), 'east': float((x1 + 1) * DLON),
              'cells': int(len(g)), 'buildings': int(len(d))}
    print(c, len(d), 'cells', len(g), 'px', w, h, 'kB', len(b.getvalue()) // 1024, flush=True)
open(OUT, 'w', encoding='utf-8').write('const GRID = ' + json.dumps(res, separators=(',', ':')) + ';\n')
print('written', OUT, os.path.getsize(OUT) // 1024, 'kB')
