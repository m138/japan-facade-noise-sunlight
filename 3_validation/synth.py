# Check of the sunlight calculation against an analytical solution for a simple layout (one long building to the south of the receptor).
"""手計算できる配置：受光点（南向きの外壁、高さ1.5 m）の真南に、東西に長い建物（幅400 m）が距離D、高さH。
解析解：太陽の光線が南の建物の北面に当たる点までの水平距離 t=D/|cos(方位-180)|、tan(高度)*t < H-1.5 なら日影。"""
import numpy as np, shapely, pandas as pd, sys
from rasterio.features import rasterize
from rasterio.transform import from_origin
def sunpos(doy, hour_jst, lat, lon):
    gam = 2 * np.pi / 365 * (doy - 1 + (hour_jst - 9 - 12) / 24)
    eqt = 229.18 * (0.000075 + 0.001868 * np.cos(gam) - 0.032077 * np.sin(gam) - 0.014615 * np.cos(2 * gam) - 0.040849 * np.sin(2 * gam))
    dec = 0.006918 - 0.399912 * np.cos(gam) + 0.070257 * np.sin(gam) - 0.006758 * np.cos(2 * gam) + 0.000907 * np.sin(2 * gam) - 0.002697 * np.cos(3 * gam) + 0.00148 * np.sin(3 * gam)
    tst = (hour_jst - 9) * 60 + eqt + 4 * lon; ha = np.radians(tst / 4 - 180); la = np.radians(lat)
    cz = np.sin(la) * np.sin(dec) + np.cos(la) * np.cos(dec) * np.cos(ha); zen = np.arccos(cz)
    az = np.degrees(np.arctan2(np.sin(ha), np.cos(ha) * np.sin(la) - np.tan(dec) * np.cos(la))) + 180
    return 90 - np.degrees(zen), az % 360
DD = np.r_[np.arange(1, 200, 1.0), np.arange(200, 1200, 3.0)]
T = np.arange(8, 16, 1 / 6) + 1 / 12; AL, AZ = sunpos(355, T, 35.69, 139.70)
rows = []
for D in (5, 10, 20, 40, 80):
    for H in (6, 10, 20, 30, 50):
        for x0 in (0.0, 0.37):   # 格子に対する位置のずれ
            z = 1.5; rx, ry = x0, 0.0
            A = shapely.box(-200, 0.6, 200, 20.6); Bb = shapely.box(-200, -D - 10, 200, -D)
            g = [A, Bb]; h = [10.0, float(H)]
            xmin, ymin, xmax, ymax = shapely.total_bounds(shapely.GeometryCollection(g)); nx = int(xmax - xmin) + 2; ny = int(ymax - ymin) + 2
            DSM = rasterize(((g[k], h[k]) for k in np.argsort(h)), out_shape=(ny, nx), transform=from_origin(xmin, ymax + 1, 1, 1), fill=0, dtype='float32'); Y0 = ymax + 1
            an = gr = 0.0
            for al, az in zip(AL, AZ):
                if al <= 0.5 or np.cos(np.radians(az - 180)) <= 0.05: continue
                t = D / abs(np.cos(np.radians(az - 180))); an += (np.tan(np.radians(al)) * t >= H - z) / 6
                tn = np.tan(np.radians(al)); ux, uy = np.sin(np.radians(az)), np.cos(np.radians(az))
                dd = DD[DD <= (DSM.max() - z) / tn]; px = rx + ux * dd; py = ry + uy * dd; zz = z + tn * dd
                ci = (px - xmin).astype(np.int32); cj = (Y0 - py).astype(np.int32); ok = (ci >= 0) & (ci < nx) & (cj >= 0) & (cj < ny)
                gr += (not ((DSM[cj.clip(0, ny - 1), ci.clip(0, nx - 1)] > zz) & ok).any()) / 6
            rows.append((D, H, x0, round(an, 3), round(gr, 3)))
R = pd.DataFrame(rows, columns=['D', 'H', 'x0', 'analytic', 'grid1m']); R['diff_min'] = ((R.grid1m - R.analytic) * 60).round(0)
print(R.to_string()); print('max |diff| min', R.diff_min.abs().max(), 'mean diff min', R.diff_min.mean().round(1))
R.to_csv('work/synth.csv', index=False)
