# Comparison of the grid-based sunlight calculation with a polygon-based calculation at sampled receptors, with sensitivity checks.
"""本研究 日照計算の照合。本番（sunH.py）と同じ受光点・太陽位置で、
A 本番の方法（1 m DSM、光線1〜3 mごと、10分ごと）
B 厳密（建物の輪郭の多角形と高さのまま、光線と多角形の交差から入る点の高さを判定）
を受光点ごとに比べる。感度：B 5分ごと、B 遮る建物を2.2 kmまで、A 0.5 m DSM、面の向き（8方位の代表値 対 実際の法線）。
usage: val.py out_csv nsample  （地点は下のSITES）"""
import sys, numpy as np, pandas as pd, shapely, pyproj, time
from rasterio.features import rasterize
from rasterio.transform import from_origin
OUT, NS = sys.argv[1], int(sys.argv[2])
SRC = {'tokyo': 'data/plateau/tokyo23_bldg.parquet', 'osaka': 'data/plateau/osaka_bldg.parquet'}
EPSG = {'tokyo': 6677, 'osaka': 6674}
SITES = [('tokyo', '新宿駅西', 139.695, 35.690), ('tokyo', '中野', 139.665, 35.707), ('tokyo', '豊洲', 139.795, 35.655),
         ('tokyo', '世田谷', 139.630, 35.630), ('osaka', '梅田', 135.497, 34.703), ('osaka', '平野', 135.550, 34.620)]
HS = [1.5, 4.0, 7.5, 10.5, 13.5, 18.0, 25.5, 36.0, 50.0]
def sunpos(doy, hour_jst, lat, lon):
    gam = 2 * np.pi / 365 * (doy - 1 + (hour_jst - 9 - 12) / 24)
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(gam) - 0.032077 * np.sin(gam) - 0.014615 * np.cos(2 * gam) - 0.040849 * np.sin(2 * gam))
    dec = 0.006918 - 0.399912 * np.cos(gam) + 0.070257 * np.sin(gam) - 0.006758 * np.cos(2 * gam) + 0.000907 * np.sin(2 * gam) - 0.002697 * np.cos(3 * gam) + 0.00148 * np.sin(3 * gam)
    tst = (hour_jst - 9) * 60 + eqt + 4 * lon; ha = np.radians(tst / 4 - 180); la = np.radians(lat)
    cz = np.sin(la) * np.sin(dec) + np.cos(la) * np.cos(dec) * np.cos(ha); zen = np.arccos(cz)
    az = np.degrees(np.arctan2(np.sin(ha), np.cos(ha) * np.sin(la) - np.tan(dec) * np.cos(la))) + 180
    return 90 - np.degrees(zen), az % 360
DD1 = np.r_[np.arange(1, 200, 1.0), np.arange(200, 1200, 3.0)]
DD05 = np.r_[np.arange(0.5, 200, 0.5), np.arange(200, 1200, 1.5)]
cache = {}
rng = np.random.default_rng(1)
rows = []
for reg, name, lon0, lat0 in SITES:
    t0 = time.time()
    if reg not in cache: cache[reg] = pd.read_parquet(SRC[reg], columns=['gid', 'lon', 'lat', 'height', 'wkb'])
    B = cache[reg]; tr = pyproj.Transformer.from_crs(6668, EPSG[reg], always_xy=True)
    cx, cy = tr.transform(lon0, lat0)
    s = B[(abs(B.lon - lon0) < 0.03) & (abs(B.lat - lat0) < 0.025)].reset_index(drop=True)
    g = shapely.from_wkb(s.wkb.values); g = shapely.make_valid(shapely.transform(g, lambda c: np.c_[tr.transform(c[:, 0], c[:, 1])]))
    h = s.height.where(s.height > 0).fillna(7.0).clip(lower=2.5).values
    cen = shapely.centroid(g); dxy = np.hypot(shapely.get_x(cen) - cx, shapely.get_y(cen) - cy)
    near = dxy < 1300   # 本番相当（タイル＋約1.1 km）
    core = np.where(dxy < 300)[0]
    # 受光点（本番と同じ作り方）
    gs = shapely.simplify(g, 0.5); R = []
    for b in core:
        for poly in getattr(gs[b], 'geoms', [gs[b]]):
            if poly.geom_type != 'Polygon' or poly.is_empty: continue
            c = np.asarray(shapely.geometry.polygon.orient(poly, 1.0).exterior.coords); a = c[:-1]; e = c[1:] - a; L = np.hypot(e[:, 0], e[:, 1])
            for (ax, ay), (ex, ey), l in zip(a, e, L):
                if l < 2: continue
                nxv, nyv = ey / l, -ex / l; az = np.degrees(np.arctan2(nxv, nyv)) % 360; dk = int(np.round(az / 45)) % 8 + 1
                k = max(1, int(round(l / 10))); fr = (np.arange(k) + 0.5) / k
                for jj, z in enumerate(HS):
                    if jj > 0 and z > h[b] - 1.0: break
                    for f in fr: R.append((ax + ex * f + nxv * 0.6, ay + ey * f + nyv * 0.6, z, b, dk, az, jj))
    R = pd.DataFrame(R, columns=['x', 'y', 'z', 'b', 'd', 'naz_true', 'j'])
    R = R.iloc[rng.choice(len(R), min(NS, len(R)), replace=False)].reset_index(drop=True)
    R['naz_bin'] = (R.d - 1) * 45.0
    # DSM（本番：1 m、近い建物だけ）と 0.5 m
    def dsm(res, sel):
        gg = g[sel]; hh = h[sel]; xmin, ymin, xmax, ymax = shapely.total_bounds(gg); nx = int((xmax - xmin) / res) + 2; ny = int((ymax - ymin) / res) + 2
        o = np.argsort(hh); D = rasterize(((gg[k], float(hh[k])) for k in o), out_shape=(ny, nx), transform=from_origin(xmin, ymax + res, res, res), fill=0, dtype='float32')
        return D, xmin, ymax + res, res
    D1 = dsm(1.0, near); D05 = dsm(0.5, near)
    tree_near = shapely.STRtree(g[near]); gn = g[near]; hn = h[near]
    tree_all = shapely.STRtree(g);
    def grid_lit(al, az, naz, D, DD):
        M, xmin, Y0, res = D; ny, nx = M.shape; HMAX = M.max()
        tn = np.tan(np.radians(al)); ux, uy = np.sin(np.radians(az)), np.cos(np.radians(az))
        face = np.cos(np.radians(az - naz)) > 0.05; out = np.zeros(len(R), bool)
        if al <= 0.5: return out
        idx = np.where(face)[0]
        if len(idx) == 0: return out
        dd = DD[DD <= (HMAX - R.z.values[idx].min()) / tn]
        px = R.x.values[idx, None] + ux * dd[None]; py = R.y.values[idx, None] + uy * dd[None]; zz = R.z.values[idx, None] + tn * dd[None]
        ci = ((px - xmin) / res).astype(np.int32); cj = ((Y0 - py) / res).astype(np.int32); ok = (ci >= 0) & (ci < nx) & (cj >= 0) & (cj < ny)
        hh = M[cj.clip(0, ny - 1), ci.clip(0, nx - 1)]; out[idx] = ~((hh > zz) & ok).any(1); return out
    def exact_lit(al, az, naz, tree, garr, harr, dmax):
        out = np.zeros(len(R), bool)
        if al <= 0.5: return out
        tn = np.tan(np.radians(al)); ux, uy = np.sin(np.radians(az)), np.cos(np.radians(az))
        face = np.cos(np.radians(az - naz)) > 0.05
        for i in np.where(face)[0]:
            x, y, z = R.x[i], R.y[i], R.z[i]; dm = min(dmax, (harr.max() - z) / tn)
            ln = shapely.LineString([(x, y), (x + ux * dm, y + uy * dm)]); p = shapely.Point(x, y)
            cand = tree.query(ln, predicate='intersects'); lit = True
            for k in cand:
                if harr[k] <= z: continue
                d_in = shapely.distance(p, shapely.intersection(garr[k], ln))
                if z + tn * d_in < harr[k]: lit = False; break
            out[i] = lit
        return out
    T10 = np.arange(8, 16, 1 / 6) + 1 / 12; T5 = np.arange(8, 16, 1 / 12) + 1 / 24
    S10 = sunpos(355, T10, lat0, lon0); S5 = sunpos(355, T5, lat0, lon0)
    A = np.zeros(len(R)); A05 = np.zeros(len(R)); Bx = np.zeros(len(R)); Bfar = np.zeros(len(R)); Bnorm = np.zeros(len(R)); B5 = np.zeros(len(R))
    nb, nt = R.naz_bin.values, R.naz_true.values
    for al, az in zip(*S10):
        A += grid_lit(al, az, nb, D1, DD1) / 6; A05 += grid_lit(al, az, nb, D05, DD05) / 6
        Bx += exact_lit(al, az, nb, tree_near, gn, hn, 1200) / 6
        Bfar += exact_lit(al, az, nb, tree_all, g, h, 2200) / 6
        Bnorm += exact_lit(al, az, nt, tree_near, gn, hn, 1200) / 6
    for al, az in zip(*S5): B5 += exact_lit(al, az, nb, tree_near, gn, hn, 1200) / 12
    R['site'] = name; R['A_grid1m'] = A; R['A_grid05m'] = A05; R['B_exact'] = Bx; R['B_exact_2km'] = Bfar; R['B_exact_truenormal'] = Bnorm; R['B_exact_5min'] = B5
    rows.append(R); print(name, len(R), 'receptors', round(time.time() - t0), 's', flush=True)
    pd.concat(rows).to_csv(OUT, index=False)
