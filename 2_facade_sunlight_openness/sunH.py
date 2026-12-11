# Direct sunlight at each façade by orientation and height at the winter solstice, the spring equinox, and the summer solstice (1-m height map of the buildings).
"""本研究：PLATEAU LOD1による外壁面×高さごとの冬至の直達日照時間。
usage: sunH.py tokyo|osaka out_dir nproc
建物を約1 km四方のタイルに分け、周囲約1.1 kmの建物も遮蔽物として1 mの高さ地図（DSM）にする。
受光点: 外壁の辺（2 m以上）を約10 mごとに分けた中点の0.6 m外側。高さ HS（騒音の表と同じ9通り）、建物の高さ−1 mを超える高さは置かない（1.5 mは必ず置く）。
冬至（2021-12-21）8〜16時、10分ごと（48時刻）。太陽が面の前（入射角の余弦>0.05）にあり、太陽方向の光線（1 mごとに200 mまで、以後3 mごとに1,200 mまで）がDSMより常に上なら日なた。
出力: 建物ごとに sun_d{k}_h{j}（冬至）、eqx_…（春分6〜18時）、wst_…（夏至14〜18時の西日）（k=1北,2北東,…,8北西＝外壁面の向き、j=高さ番号、時間/日、辺の長さで重み付けした平均）。"""
import sys, os, time, numpy as np, pandas as pd, shapely, pyproj
from rasterio.features import rasterize
from rasterio.transform import from_origin
from multiprocessing import Pool
REG, OUT, NP = sys.argv[1], sys.argv[2], int(sys.argv[3]); os.makedirs(OUT + '/tiles', exist_ok=True)
SRC = {'tokyo': 'data/plateau/tokyo23_bldg.parquet', 'osaka': 'data/plateau/osaka_bldg.parquet',
       'sapporo': 'data/bldg_sapporo/sapporo_bldg.parquet', 'fukuoka': 'data/bldg_fukuoka/fukuoka_bldg.parquet', 'sendai': 'data/bldg_sendai/sendai_bldg.parquet', 'nagoya': 'data/bldg_nagoya/nagoya_bldg.parquet', 'hiroshima': 'data/bldg_hiroshima/hiroshima_bldg.parquet'}[REG]
EPSG, LAT0, LON0 = {'tokyo': (6677, 35.69, 139.70), 'osaka': (6674, 34.67, 135.51), 'sapporo': (6680, 43.06, 141.35), 'fukuoka': (6670, 33.59, 130.40), 'sendai': (6678, 38.27, 140.87), 'nagoya': (6675, 35.15, 136.93), 'hiroshima': (6671, 34.42, 132.46)}[REG]
HS = [1.5, 4.0, 7.5, 10.5, 13.5, 18.0, 25.5, 36.0, 50.0]
DX, DY, BX, BY = 0.011, 0.009, 0.0125, 0.0100
B = pd.read_parquet(SRC, columns=['gid', 'lon', 'lat', 'height', 'wkb'])
ix = np.floor(B.lon / DX).astype(int); iy = np.floor(B.lat / DY).astype(int); B['t'] = list(zip(ix, iy)); tiles = sorted(set(B.t))
def sun(doy, hour_jst, lat=LAT0, lon=LON0):
    gam = 2 * np.pi / 365 * (doy - 1 + (hour_jst - 9 - 12) / 24)
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(gam) - 0.032077 * np.sin(gam) - 0.014615 * np.cos(2 * gam) - 0.040849 * np.sin(2 * gam))
    dec = 0.006918 - 0.399912 * np.cos(gam) + 0.070257 * np.sin(gam) - 0.006758 * np.cos(2 * gam) + 0.000907 * np.sin(2 * gam) - 0.002697 * np.cos(3 * gam) + 0.00148 * np.sin(3 * gam)
    tst = (hour_jst - 9) * 60 + eqt + 4 * lon; ha = np.radians(tst / 4 - 180); la = np.radians(lat)
    cz = np.sin(la) * np.sin(dec) + np.cos(la) * np.cos(dec) * np.cos(ha); zen = np.arccos(cz)
    az = np.degrees(np.arctan2(np.sin(ha), np.cos(ha) * np.sin(la) - np.tan(dec) * np.cos(la))) + 180
    return 90 - np.degrees(zen), az % 360
SCN = {'sun': (355, 8, 16), 'eqx': (80, 6, 18), 'wst': (172, 14, 18)}   # 冬至8〜16時（主）、春分6〜18時、夏至14〜18時（西日）
SUNS = {k: sun(d, np.arange(a, b, 1 / 6) + 1 / 12) for k, (d, a, b) in SCN.items()}
DD = np.r_[np.arange(1, 200, 1.0), np.arange(200, 1200, 3.0)]
def run(t):
    i, j = t; out = f'{OUT}/tiles/t_{i}_{j}.parquet'
    if os.path.exists(out): return 0
    x0, x1, y0, y1 = i * DX, (i + 1) * DX, j * DY, (j + 1) * DY
    s = B[(B.lon >= x0 - BX) & (B.lon < x1 + BX) & (B.lat >= y0 - BY) & (B.lat < y1 + BY)].reset_index(drop=True)
    core = ((s.lon >= x0) & (s.lon < x1) & (s.lat >= y0) & (s.lat < y1)).values
    tr = pyproj.Transformer.from_crs(6668, EPSG, always_xy=True)
    g = shapely.from_wkb(s.wkb.values); g = shapely.transform(g, lambda c: np.c_[tr.transform(c[:, 0], c[:, 1])]); g = shapely.make_valid(g)
    h = s.height.where(s.height > 0).fillna(7.0).clip(lower=2.5).values
    xmin, ymin, xmax, ymax = shapely.total_bounds(g); nx = int(xmax - xmin) + 2; ny = int(ymax - ymin) + 2
    o = np.argsort(h)
    DSM = rasterize(((g[k], float(h[k])) for k in o), out_shape=(ny, nx), transform=from_origin(xmin, ymax + 1, 1, 1), fill=0, dtype='float32')  # 行0が北
    Y0 = ymax + 1; HMAX = DSM.max()
    gs = shapely.simplify(g, 0.5); rx = []; ry = []; rz = []; rb = []; rd = []; rl = []; rj = []
    for b in np.where(core)[0]:
        for poly in getattr(gs[b], 'geoms', [gs[b]]):
            if poly.geom_type != 'Polygon' or poly.is_empty: continue
            c = np.asarray(shapely.geometry.polygon.orient(poly, 1.0).exterior.coords); a = c[:-1]; e = c[1:] - a; L = np.hypot(e[:, 0], e[:, 1])
            for (ax, ay), (ex, ey), l in zip(a, e, L):
                if l < 2: continue
                nxv, nyv = ey / l, -ex / l; az = np.degrees(np.arctan2(nxv, nyv)) % 360; dk = int(np.round(az / 45)) % 8 + 1
                k = max(1, int(round(l / 10))); fr = (np.arange(k) + 0.5) / k
                for jj, z in enumerate(HS):
                    if jj > 0 and z > h[b] - 1.0: break
                    rx += list(ax + ex * fr + nxv * 0.6); ry += list(ay + ey * fr + nyv * 0.6); rz += [z] * k; rb += [b] * k; rd += [dk] * k; rl += [l / k] * k; rj += [jj] * k
    if not rx: pd.DataFrame().to_parquet(out); return 0
    rx, ry, rz = map(np.asarray, (rx, ry, rz)); rb = np.asarray(rb); rd = np.asarray(rd); rl = np.asarray(rl); rj = np.asarray(rj)
    naz = (rd - 1) * 45.0; N = len(rx); R = pd.DataFrame({'b': rb, 'd': rd, 'j': rj, 'w': rl}); Ws = []
    for key, (ALT, SAZ) in SUNS.items():
        lit = np.zeros(N, np.float32)
        for al, az in zip(ALT, SAZ):
            if al <= 0.5: continue
            tn = np.tan(np.radians(al)); ux, uy = np.sin(np.radians(az)), np.cos(np.radians(az))
            idx = np.where(np.cos(np.radians(az - naz)) > 0.05)[0]
            if len(idx) == 0: continue
            dmax = (HMAX - rz[idx].min()) / tn; dd = DD[DD <= dmax]
            sh = np.zeros(len(idx), bool)
            for s0 in range(0, len(idx), 8000):
                jx = idx[s0:s0 + 8000]
                px = rx[jx, None] + ux * dd[None]; py = ry[jx, None] + uy * dd[None]; zz = rz[jx, None] + tn * dd[None]
                ci = (px - xmin).astype(np.int32); cj = (Y0 - py).astype(np.int32); ok = (ci >= 0) & (ci < nx) & (cj >= 0) & (cj < ny)
                hh = DSM[cj.clip(0, ny - 1), ci.clip(0, nx - 1)]; sh[s0:s0 + 8000] = ((hh > zz) & ok).any(1)
            lit[idx[~sh]] += 1 / 6
        R['hw'] = lit * rl; A = R.groupby(['b', 'd', 'j'])[['w', 'hw']].sum(); A['v'] = (A.hw / A.w).astype('float32')
        W = A.v.unstack(['d', 'j']); W.columns = [f'{key}_d{d}_h{j}' for d, j in W.columns]; Ws.append(W)
    W = pd.concat(Ws, axis=1); W.index = s.gid.values[W.index]; W.index.name = 'gid'; W = W.reset_index()
    W['height'] = pd.Series(h, index=s.gid.values).groupby(level=0).first().reindex(W.gid).values
    W.to_parquet(out); return N
if __name__ == '__main__':
    todo = tiles if len(sys.argv) < 5 else [tiles[int(k)] for k in sys.argv[4].split(',')]
    print(REG, 'buildings', len(B), 'tiles', len(tiles), 'todo', len(todo), flush=True); t0 = time.time(); n = 0
    with Pool(NP) as p:
        for k, r in enumerate(p.imap_unordered(run, todo)):
            n += r
            if k % 20 == 0: print(f'{k+1}/{len(todo)} tiles, receptors {n}, {time.time()-t0:.0f}s', flush=True)
    print('done', time.time() - t0, flush=True)
