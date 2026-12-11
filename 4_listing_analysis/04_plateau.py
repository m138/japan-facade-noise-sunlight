# Step 4: match the listed buildings to the PLATEAU buildings of the façade noise tables (Tokyo and Osaka).
"""Step 4（第3版・東京23区または大阪市）. 掲載期間データの建物を、PLATEAUの建物（外壁の面ごとの遮蔽つき夜間騒音の表）に対応づける。
先に 01_extract.py と 02_noise.py を実行しておくこと。このあと 03_regress.py を実行すると、末尾に「P. 建物の遮蔽を入れた騒音」の表が加わる。
使い方: python 04_plateau.py  <作業フォルダ>  <tokyo23_bldg.parquet または osaka_bldg.parquet を置いたフォルダ（1つのフォルダに入れるのはどちらか一方）>
出力（作業フォルダ内）: plateau_match.parquet, log_04.txt"""
import sys, os, glob, numpy as np, pandas as pd, shapely, pyproj
W, PL = sys.argv[1], sys.argv[2]; log = open(f'{W}/log_04.txt', 'w', encoding='utf-8')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); log.write(s + '\n'); log.flush()
files = sorted(glob.glob(os.path.join(PL, '*_bldg.parquet')))
if not files: P('*_bldg.parquet が見つかりません:', PL); sys.exit(1)
T = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True).sort_values('mean1').drop_duplicates('gid').reset_index(drop=True); P('PLATEAUの建物', len(T), '（', len(files), 'ファイル）')
EP = 6674 if float(T.lon.mean()) < 137.5 else 6677; P('平面直角座標系 EPSG', EP, '（大阪は6674、東京は6677）')
tr = pyproj.Transformer.from_crs(6668, EP, always_xy=True); f = lambda c: np.c_[tr.transform(c[:, 0], c[:, 1])]
poly = shapely.make_valid(shapely.transform(shapely.from_wkb(T.wkb.values), f)); tree = shapely.STRtree(poly)
B = pd.read_parquet(f'{W}/buildings.parquet'); x, y = tr.transform(B.lon.values, B.lat.values); pts = shapely.points(x, y)
bx0, by0, bx1, by1 = shapely.total_bounds(poly); inside = (x > bx0 - 50) & (x < bx1 + 50) & (y > by0 - 50) & (y < by1 + 50); P('掲載期間データの建物', len(B), '／PLATEAUの範囲内', int(inside.sum()))
j, dist = tree.query_nearest(pts[inside], max_distance=15.0, return_distance=True, all_matches=False)
bi = np.where(inside)[0][j[0]]; M = T.drop(columns='wkb').iloc[j[1]].reset_index(drop=True); M.insert(0, 'bid', B.bid.values[bi]); M['pdist'] = dist
P('対応づけできた建物', len(M), '（範囲内の', round(len(M) / max(inside.sum(), 1), 3), '）／うち建物の輪郭の中', round(float((dist == 0).mean()), 3), '／輪郭までの距離の分位 [m] 75%,90%:', np.quantile(dist, [.75, .9]).round(1).tolist())
A = pd.read_parquet(f'{W}/ads.parquet', columns=['bid', 'house_kaisuu']).groupby('bid').house_kaisuu.median(); k = M.bid.map(A)
ok = k.notna() & (M.height > 0); P('確認：広告の建物階数とPLATEAUの建物の高さの相関', round(float(np.corrcoef(k[ok], M.height[ok])[0, 1]), 3), '／高さ÷階数の中央値 [m]', round(float((M.height[ok] / k[ok]).median()), 2))
M.to_parquet(f'{W}/plateau_match.parquet', index=False)
P('遮蔽なし（最も騒がしい面）55 dB以上', round(float((M.max0 >= 55).mean()), 3), '65 dB以上', round(float((M.max0 >= 65).mean()), 3), '／遮蔽あり 55 dB以上', round(float((M.max1 >= 55).mean()), 3), '65 dB以上', round(float((M.max1 >= 65).mean()), 3))
P('完了: plateau_match.parquet', len(M), '行。続けて python src/03_regress.py', W, 'を実行してください')
