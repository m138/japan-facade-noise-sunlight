# Openness in front of each façade by orientation and height: distance to the nearest taller building and visible sky fraction.
"""本研究：PLATEAU LOD1による外壁面×高さごとの「前の開け具合」（眺望・明るさの代理）。
usage: openH7.py tokyo|osaka|sapporo|sendai|nagoya|hiroshima|fukuoka out_dir nproc [tile indices]
受光点は sunH.py と同じ（外壁の辺2 m以上を約10 mごと、0.6 m外側、高さ HS の9通り、建物の高さ−1 mまで）。
各受光点から水平に光線を延ばし（1 mごと100 mまで、以後2 mごと300 mまで）、1 mの高さ地図（DSM）で
 fd  ＝面の正面方向で、受光点の高さより高い建物に当たるまでの距離（m、300 mで打ち切り）

 opn ＝空の見える割合の目安：各方向で 1−sin(仰角) を cos(正面とのずれ) で重み付けした平均（0〜1、何もなければ1）
を求め、建物×面の向き×高さごとに辺の長さで重み付けして平均する。列 fd_d{k}_h{j}, hz_…, opn_…。"""
import sys, os, time, numpy as np, pandas as pd, shapely, pyproj
from rasterio.features import rasterize
from rasterio.transform import from_origin
from multiprocessing import Pool
REG, OUT, NP = sys.argv[1], sys.argv[2], int(sys.argv[3]); os.makedirs(OUT + '/tiles', exist_ok=True)
SRC = {'tokyo': 'data/plateau/tokyo23_bldg.parquet', 'osaka': 'data/plateau/osaka_bldg.parquet',
       'mock': 'work/mock_bldg.parquet', **{c: f'data/bldg_{c}/{c}_bldg.parquet' for c in ['sapporo', 'sendai', 'nagoya', 'hiroshima', 'fukuoka']}}[REG]
EPSG = {'tokyo': 6677, 'osaka': 6674, 'mock': 6677, 'sapporo': 6680, 'sendai': 6678, 'nagoya': 6675, 'hiroshima': 6671, 'fukuoka': 6670}[REG]   # sunH.py と同じ
HS = [1.5, 4.0, 7.5, 10.5, 13.5, 18.0, 25.5, 36.0, 50.0]
DX, DY, BX, BY = 0.011, 0.009, 0.0040, 0.0032   # 周囲約350 mを遮蔽物に含める
B = pd.read_parquet(SRC, columns=['gid', 'lon', 'lat', 'height', 'wkb'])
ix = np.floor(B.lon / DX).astype(int); iy = np.floor(B.lat / DY).astype(int); B['t'] = list(zip(ix, iy)); tiles = sorted(set(B.t))
DD = np.r_[np.arange(1, 100, 1.0), np.arange(100, 301, 2.0)]; DMAX = 300.0
OFF = np.arange(-80, 81, 20.0); WOFF = np.cos(np.radians(OFF)); WOFF = WOFF / WOFF.sum()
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
    DSM = rasterize(((g[k], float(h[k])) for k in o), out_shape=(ny, nx), transform=from_origin(xmin, ymax + 1, 1, 1), fill=0, dtype='float32')
    Y0 = ymax + 1
    gs = shapely.simplify(g, 0.5); rx = []; ry = []; rz = []; rb = []; rd = []; rl = []; rj = []; ra = []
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
                    rx += list(ax + ex * fr + nxv * 0.6); ry += list(ay + ey * fr + nyv * 0.6); rz += [z] * k; rb += [b] * k; rd += [dk] * k; rl += [l / k] * k; rj += [jj] * k; ra += [az] * k
    if not rx: pd.DataFrame().to_parquet(out); return 0
    rx, ry, rz, ra = map(np.asarray, (rx, ry, rz, ra)); N = len(rx)
    R = pd.DataFrame({'b': rb, 'd': rd, 'j': rj, 'w': rl})
    fd = np.full(N, DMAX, np.float32); hz = np.zeros(N, np.float32); opn = np.zeros(N, np.float32)
    for s0 in range(0, N, 6000):
        sl = slice(s0, s0 + 6000)
        for off, wo in zip(OFF, WOFF):
            th = np.radians(ra[sl] + off); ux, uy = np.sin(th), np.cos(th)
            px = rx[sl, None] + ux[:, None] * DD[None]; py = ry[sl, None] + uy[:, None] * DD[None]
            ci = (px - xmin).astype(np.int32); cj = (Y0 - py).astype(np.int32); ok = (ci >= 0) & (ci < nx) & (cj >= 0) & (cj < ny)
            hh = np.where(ok, DSM[cj.clip(0, ny - 1), ci.clip(0, nx - 1)], 0.0)
            el = np.arctan2(hh - rz[sl, None], DD[None]).max(1).clip(min=0)        # 地平の仰角（ラジアン）
            hz[sl] += wo * np.degrees(el); opn[sl] += wo * (1 - np.sin(el))
            if off == 0:
                hit = hh > rz[sl, None]; anyh = hit.any(1); fd[sl] = np.where(anyh, DD[hit.argmax(1)], DMAX)
    R['fd'] = fd * R.w; R['hz'] = hz * R.w; R['opn'] = opn * R.w
    A = R.groupby(['b', 'd', 'j'])[['w', 'fd', 'hz', 'opn']].sum()
    Ws = []
    for key in ('fd', 'hz', 'opn'):
        v = (A[key] / A.w).astype('float32').unstack(['d', 'j']); v.columns = [f'{key}_d{d}_h{jj}' for d, jj in v.columns]; Ws.append(v)
    W = pd.concat(Ws, axis=1); W.index = s.gid.values[W.index]; W.index.name = 'gid'; W = W.reset_index()
    W.to_parquet(out); return N
if __name__ == '__main__':
    todo = tiles if len(sys.argv) < 5 else [tiles[int(k)] for k in sys.argv[4].split(',')]
    print(REG, 'buildings', len(B), 'tiles', len(tiles), 'todo', len(todo), flush=True); t0 = time.time(); n = 0
    with Pool(NP) as p:
        for k, r in enumerate(p.imap_unordered(run, todo)):
            n += r
            if k % 20 == 0: print(f'{k+1}/{len(todo)} tiles, receptors {n}, {time.time()-t0:.0f}s', flush=True)
    print('done', time.time() - t0, flush=True)
