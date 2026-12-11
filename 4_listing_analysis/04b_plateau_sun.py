# Step 4b: match the listed buildings to the PLATEAU buildings (the other five cities).
"""Step 4b（本研究・騒音の表がない都市：札幌市・福岡市）. 掲載期間データの建物を PLATEAU の建物に対応づける（日照の計算用）。
先に 01_extract.py と 02_noise.py を実行しておくこと。
使い方: python src/04b_plateau_sun.py  作業フォルダ  sapporo_bldg.parquet または fukuoka_bldg.parquet を置いたフォルダ（1つのフォルダにどちらか一方）
出力（作業フォルダ内）: plateau_match.parquet, log_04b.txt"""
import sys, os, glob, numpy as np, pandas as pd, shapely, pyproj
W, PL = sys.argv[1], sys.argv[2]; log = open(f'{W}/log_04b.txt', 'w', encoding='utf-8')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); log.write(s + '\n'); log.flush()
files = sorted(glob.glob(os.path.join(PL, '*_bldg.parquet')))
if not files: P('*_bldg.parquet が見つかりません:', PL); sys.exit(1)
T = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True).drop_duplicates('gid').reset_index(drop=True); P('PLATEAUの建物', len(T), '（', len(files), 'ファイル）')
lat = float(T.lat.mean()); EP = 6680 if lat > 41 else 6670 if lat < 34.5 else 6677
P('平面直角座標系 EPSG', EP, '（札幌は6680、福岡は6670）')
tr = pyproj.Transformer.from_crs(6668, EP, always_xy=True); f = lambda c: np.c_[tr.transform(c[:, 0], c[:, 1])]
poly = shapely.make_valid(shapely.transform(shapely.from_wkb(T.wkb.values), f)); tree = shapely.STRtree(poly)
B = pd.read_parquet(f'{W}/buildings.parquet'); x, y = tr.transform(B.lon.values, B.lat.values); pts = shapely.points(x, y)
bx0, by0, bx1, by1 = shapely.total_bounds(poly); inside = (x > bx0 - 50) & (x < bx1 + 50) & (y > by0 - 50) & (y < by1 + 50); P('掲載期間データの建物', len(B), '／PLATEAUの範囲内', int(inside.sum()))
if inside.sum() == 0:
    pc = pd.read_parquet(f'{W}/ads.parquet', columns=['addr1_1']).addr1_1.value_counts().head(3).to_dict()
    P('エラー：掲載期間データの建物が、PLATEAUの建物の範囲に1件も入りません。')
    P('  作業フォルダの都道府県コード（件数）:', pc, '／ PLATEAUの建物の中心 緯度', round(lat, 2), '経度', round(float(T.lon.mean()), 2))
    P('  01_extract.py の最後の数字（都道府県コード）が都市と合っているか確認してください（札幌市は 1、仙台市は 4、名古屋市は 23、広島市は 34、福岡市は 40）。')
    sys.exit(1)
j, dist = tree.query_nearest(pts[inside], max_distance=15.0, return_distance=True, all_matches=False)
bi = np.where(inside)[0][j[0]]; M = T.drop(columns='wkb').iloc[j[1]].reset_index(drop=True); M.insert(0, 'bid', B.bid.values[bi]); M['pdist'] = dist
P('対応づけできた建物', len(M), '（範囲内の', round(len(M) / max(inside.sum(), 1), 3), '）／うち建物の輪郭の中', round(float((dist == 0).mean()), 3), '／輪郭までの距離の分位 [m] 75%,90%:', np.quantile(dist, [.75, .9]).round(1).tolist())
A = pd.read_parquet(f'{W}/ads.parquet', columns=['bid', 'house_kaisuu']).groupby('bid').house_kaisuu.median(); k = M.bid.map(A)
ok = k.notna() & (M.height > 0); P('確認：広告の建物階数とPLATEAUの建物の高さの相関', round(float(np.corrcoef(k[ok], M.height[ok])[0, 1]), 3), '／高さ÷階数の中央値 [m]', round(float((M.height[ok] / k[ok]).median()), 2))
M.to_parquet(f'{W}/plateau_match.parquet', index=False)
P('完了: plateau_match.parquet', len(M), '行。続けて 15_sunlight.py、16_label.py、19_hetero.py を実行してください')
