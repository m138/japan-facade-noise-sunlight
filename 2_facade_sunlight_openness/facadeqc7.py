# Angle between the façade edges and the center of their orientation group, and a shape index of the footprint, for each building.
"""本研究 第13版：外壁面の方位の確かさ（建物ごと）。sunH.py と同じ投影・単純化・辺の扱い（2 m以上）で、
各方位（8方位）の外壁の辺が、その方位の中心からどれだけずれているか（辺の長さで重み付けした平均、度）と、建物の形の単純さを求める。
usage: facadeqc7.py tokyo|osaka|sapporo|sendai|nagoya|hiroshima|fukuoka out.parquet [nrows]
出力列: gid, rect（建物面積÷最小外接長方形の面積）, nsec（辺のある方位の数）, off_d1..off_d8（方位k の辺の中心からのずれの平均、0〜22.5度、辺がなければ欠測）"""
import sys, time, numpy as np, pandas as pd, shapely, pyproj
REG, OUT = sys.argv[1], sys.argv[2]; NR = int(sys.argv[3]) if len(sys.argv) > 3 else None
SRC = {'tokyo': 'data/plateau/tokyo23_bldg.parquet', 'osaka': 'data/plateau/osaka_bldg.parquet', **{c: f'data/bldg_{c}/{c}_bldg.parquet' for c in ['sapporo', 'sendai', 'nagoya', 'hiroshima', 'fukuoka']}}[REG]
EPSG = {'tokyo': 6677, 'osaka': 6674, 'sapporo': 6680, 'sendai': 6678, 'nagoya': 6675, 'hiroshima': 6671, 'fukuoka': 6670}[REG]   # sunH.py と同じ
t0 = time.time()
B = pd.read_parquet(SRC, columns=['gid', 'wkb'])
if NR: B = B.iloc[:NR]
tr = pyproj.Transformer.from_crs(6668, EPSG, always_xy=True)
g = shapely.from_wkb(B.wkb.values); g = shapely.transform(g, lambda c: np.c_[tr.transform(c[:, 0], c[:, 1])]); g = shapely.make_valid(g)
ar = shapely.area(g); mr = shapely.area(shapely.minimum_rotated_rectangle(g))
rect = np.where(mr > 0, ar / np.where(mr > 0, mr, 1), np.nan)
print('valid', time.time() - t0, flush=True)
gs = shapely.simplify(g, 0.5)
parts, pidx = shapely.get_parts(gs, return_index=True)
isp = shapely.get_type_id(parts) == 3; parts = parts[isp]; pidx = pidx[isp]
rings = shapely.get_exterior_ring(parts)
xy, ridx = shapely.get_coordinates(rings, return_index=True)
same = ridx[1:] == ridx[:-1]
x0, y0, x1, y1 = xy[:-1, 0], xy[:-1, 1], xy[1:, 0], xy[1:, 1]
cr = (x0 * y1 - x1 * y0) * same
sa = np.bincount(ridx[:-1], weights=cr, minlength=len(rings)) / 2   # 符号つき面積（正＝反時計回り）
ex, ey = (x1 - x0)[same], (y1 - y0)[same]; er = ridx[:-1][same]
L = np.hypot(ex, ey); ok = L >= 2; ex, ey, er, L = ex[ok], ey[ok], er[ok], L[ok]
s = np.where(sa[er] >= 0, 1.0, -1.0)   # 反時計回りなら外向き法線は (ey, -ex)
nx, ny = s * ey / L, -s * ex / L
az = np.degrees(np.arctan2(nx, ny)) % 360; dk = np.round(az / 45).astype(int) % 8 + 1
off = np.abs(((az - (dk - 1) * 45) + 180) % 360 - 180)
bi = pidx[er]
D = pd.DataFrame({'b': bi, 'd': dk, 'w': L, 'wo': L * off})
A = D.groupby(['b', 'd'])[['w', 'wo']].sum(); A['off'] = (A.wo / A.w).astype('float32')
W = A.off.unstack('d'); W.columns = [f'off_d{k}' for k in W.columns]
for k in range(1, 9):
    if f'off_d{k}' not in W: W[f'off_d{k}'] = np.nan
W = W[[f'off_d{k}' for k in range(1, 9)]]
R = pd.DataFrame({'gid': B.gid.values, 'rect': rect.astype('float32')})
R = R.join(W, how='left')
R['nsec'] = R[[f'off_d{k}' for k in range(1, 9)]].notna().sum(1).astype('int8')
R = R.groupby('gid', sort=False).first().reset_index()
for c in [f'off_d{k}' for k in range(1, 9)] + ['rect']: R[c] = R[c].round(2).astype('float32')
R.to_parquet(OUT, compression='zstd')
print(REG, 'buildings', len(R), 'sec', round(time.time() - t0), flush=True)
print(R.describe().T[['mean', '50%']].round(2).to_string())
