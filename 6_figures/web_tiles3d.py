# Data for the 3D view (docs/3d.html): every building of the seven cities in tiles of about 500 m,
# with the footprint and the values by façade orientation (8) and height (9) from the Zenodo tables.
# usage: python web_tiles3d.py TABLE_DIR OUT_DIR
# Binary tile t3/{city}/{ix}_{iy}.bin.gz (gzip; little-endian), one record per building:
#   uint16 n (vertices), uint16 height x 10, int16 x[n], int16 y[n] (1e-6 degrees from the tile's south-west corner),
#   uint8 orientation mask (bit k = orientation k+1 has a value), uint8 m (number of heights kept, from 1.5 m up),
#   uint16 noise[count(mask) * m] (0.1 dB), uint16 sunlight[count(mask) * m] (minutes); 65535 = no value.
import sys, os, json, struct, gzip, numpy as np, pandas as pd, shapely
D, OUT = sys.argv[1], sys.argv[2]
DLON, DLAT = 0.0055, 0.0045          # about 500 m x 500 m
NONE = 65535
CITIES = ('sapporo', 'sendai', 'tokyo23', 'nagoya', 'osaka', 'hiroshima', 'fukuoka')
idx = {'dlon': DLON, 'dlat': DLAT, 'cities': {}}
for c in CITIES:
    B = pd.read_parquet(f'{D}/{c}_bldg.parquet', columns=['gid', 'lon', 'lat', 'height', 'wkb']).drop_duplicates('gid').reset_index(drop=True)
    hc = [f'L1_dir{k}_h{j}' for k in range(1, 9) for j in range(9)]; sc = [f'sun_d{k}_h{j}' for k in range(1, 9) for j in range(9)]
    H = pd.read_parquet(f'{D}/{c}_bldgH.parquet', columns=['gid'] + hc).drop_duplicates('gid').set_index('gid').reindex(B.gid)
    S = pd.read_parquet(f'{D}/{c}_sunJ.parquet', columns=['gid'] + sc).drop_duplicates('gid').set_index('gid').reindex(B.gid)
    N = np.rint(H.to_numpy('float64') * 10); M = np.rint(S.to_numpy('float64') * 60); del H, S
    N = np.where(np.isnan(N), NONE, np.clip(N, 0, NONE - 1)).astype('<u2').reshape(-1, 8, 9)
    M = np.where(np.isnan(M), NONE, np.clip(M, 0, NONE - 1)).astype('<u2').reshape(-1, 8, 9)
    has = (N != NONE) | (M != NONE)                                  # building x orientation x height
    omask = has.any(2)                                               # orientation has any value
    hj = has.any(1); nh = np.where(hj.any(1), 9 - np.argmax(hj[:, ::-1], 1), 0)   # heights kept: up to the highest with a value
    G = shapely.from_wkb(B.wkb.values)
    ok = ~(shapely.is_missing(G) | shapely.is_empty(G))
    ix = np.floor(B.lon.values / DLON).astype(int); iy = np.floor(B.lat.values / DLAT).astype(int)
    order = np.lexsort((iy, ix)); tiles = {}
    os.makedirs(os.path.join(OUT, c), exist_ok=True)
    nb = 0
    for i in order:
        if not ok[i]: continue
        g = G[i]
        if g.geom_type != 'Polygon':
            ps = [p for p in getattr(g, 'geoms', []) if p.geom_type == 'Polygon']
            if not ps: continue
            g = max(ps, key=lambda q: q.area)
        g = shapely.orient_polygons(shapely.simplify(g, 0.000003), exterior_cw=False)
        xy = np.asarray(g.exterior.coords)[:-1]
        if len(xy) < 3: continue
        k = (ix[i], iy[i]); x0, y0 = k[0] * DLON, k[1] * DLAT
        xs = np.rint((xy[:, 0] - x0) * 1e6); ys = np.rint((xy[:, 1] - y0) * 1e6)
        assert np.abs(xs).max() < 32767 and np.abs(ys).max() < 32767
        om = omask[i]; m = int(nh[i]); ks = np.where(om)[0]
        mask = int(sum(1 << int(q) for q in ks))
        rec = struct.pack('<HH', len(xy), min(int(round(float(B.height.values[i]) * 10)), NONE)) + xs.astype('<i2').tobytes() + ys.astype('<i2').tobytes() \
            + struct.pack('<BB', mask, m) + N[i][ks, :m].tobytes() + M[i][ks, :m].tobytes()
        tiles.setdefault(k, []).append(rec); nb += 1
    size = 0
    for (a, b), recs in tiles.items():
        blob = b''.join(recs); size += len(blob)
        open(os.path.join(OUT, c, f'{a}_{b}.bin.gz'), 'wb').write(gzip.compress(blob, 9, mtime=0))
    idx['cities'][c] = {'tiles': sorted([[int(a), int(b), len(r)] for (a, b), r in tiles.items()]), 'buildings': nb}
    print(c, 'buildings', nb, 'tiles', len(tiles), 'MB', round(size / 1e6, 1), 'max per tile', max(len(r) for r in tiles.values()), flush=True)
open(os.path.join(OUT, 'index.js'), 'w', encoding='utf-8').write('const T3 = ' + json.dumps(idx, separators=(',', ':')) + ';\n')
