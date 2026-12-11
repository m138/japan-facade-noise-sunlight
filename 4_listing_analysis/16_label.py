# -*- coding: utf-8 -*-
# Asking rent by listed window orientation crossed with categories of winter-solstice sunlight.
"""本研究 追加の確認：「南向き」の上乗せは実際の日照によるのか（南向き×日照の区分）。
使い方: python src/16_label.py work_tokyo sunJ plateauH
        python src/16_label.py work_osaka sunJ plateauH
  1つ目は 04_plateau.py を実行した作業フォルダ、2つ目は tokyo23_sunJ.parquet と osaka_sunJ.parquet を置いたフォルダ、
  3つ目（省略可）は本研究の高さ別の騒音 *_bldgH.parquet のフォルダ（騒音の調整に使う）。
出力: 作業フォルダの label_J.txt（これを返送してください）。集計表だけで、個々の物件の情報は含みません。
日照: 住戸の窓の向き（8方位）の外壁面、住戸の階に応じた高さ（13_floor_noise.py と同じ区分）の、冬至8〜16時の直達日照時間（時間/日）。
  その向きの外壁面がない場合は両隣の方位の平均、その高さに値がない場合（建物の高さを超える）は下の高さの値を使う。"""
import sys, os, numpy as np, pandas as pd
import glob
W = sys.argv[1]; PS = sys.argv[2]; PH = sys.argv[3] if len(sys.argv) > 3 else None; out = open(f'{W}/label_J.txt', 'w', encoding='utf-8')
MODE = open(f'{W}/mode.txt').read().strip() if os.path.exists(f'{W}/mode.txt') else 'rent'
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); out.write(s + '\n'); out.flush()
d = pd.read_parquet(f'{W}/ads.parquet').merge(pd.read_parquet(f'{W}/buildings_noise.parquet'), on='bid', how='inner')
d['start'] = pd.to_datetime(d.pub_start_date, errors='coerce'); d['year'] = d.start.dt.year; d['yq'] = d.year * 10 + d.start.dt.quarter
d['age'] = d.year + (d.start.dt.month - 1) / 12 - (d.kenchiku_date // 100 + (d.kenchiku_date % 100 - 1) / 12)
n0 = len(d)
if MODE == 'sale':
    d['rent'] = d.money_room
    d = d[(d.rent >= 1e6) & (d.rent <= 1e9) & (d.house_area >= 15) & (d.house_area <= 250) & (d.age >= -3) & (d.age <= 70) & d.year.between(2018, 2024)].copy()
    d['ppm'] = d.rent / d.house_area; d = d[(d.ppm >= 3e4) & (d.ppm <= 5e6)].copy()
else:
    d['rent'] = d.money_combo.where(d.money_combo > 0, d.money_room.fillna(0) + d.money_kyoueki.fillna(0))
    d = d[(d.rent >= 10000) & (d.rent <= 1000000) & (d.house_area >= 10) & (d.house_area <= 200) & (d.age >= -1) & (d.age <= 70) & d.year.between(2018, 2024)].copy()
    d['ppm'] = d.rent / d.house_area; d = d[(d.ppm >= 400) & (d.ppm <= 12000)].copy()
# 同じ住戸・同じ年の重複広告を1件にまとめる
def dedup(d):
    d['ukey'] = pd.util.hash_pandas_object(pd.DataFrame({'a': d.bid.values, 'b': d.room_kaisuu.fillna(-99).values, 'c': d.house_area.round(1).values, 'e': d.window_angle.fillna(0).values, 'f': d.madori_number_all.fillna(0).values}), index=False).values
    d = d.sort_values('start'); d['rent'] = d.groupby(['ukey', 'year']).rent.transform('median'); return d.drop_duplicates(['ukey', 'year']).reset_index(drop=True)
d = dedup(d)
d['y'] = np.log(d.rent); d['larea'] = np.log(d.house_area); d['age2'] = d.age ** 2 / 100; d['floor'] = d.room_kaisuu.clip(-1, 60); d['floors'] = d.house_kaisuu.clip(1, 60)
d['top'] = ((d.room_kaisuu == d.house_kaisuu) & (d.house_kaisuu >= 2)).astype(float); d['first'] = (d.room_kaisuu == 1).astype(float)
d['lwalk'] = np.log1p(d.walk_distance1.clip(0, 5000)); d['bus'] = d.bus_time1.notna().astype(float); d['apt'] = (d.bukken_type == 3102).astype(float); d['new'] = (d.flg_new == 1).astype(float)
for c in ('floor', 'floors', 'lwalk'): d[c] = d[c].fillna(d[c].median())
d['muni'] = (d.addr1_1 * 1000 + d.addr1_2).astype('int64'); d['town'] = pd.factorize(d.muni.astype(str) + '_' + d.addr2_name.astype(str))[0]
d['mesh250'] = (np.floor(d.lat / 0.00225).astype('int64') * 1000000 + np.floor(d.lon / 0.0028125).astype('int64')); d['mesh100'] = (np.floor(d.lat / 0.0009).astype('int64') * 1000000 + np.floor(d.lon / 0.001125).astype('int64'))
d['L'] = d.L21; d['Lx'] = d.L - 40
BINS = [(40.0001, 45, 'L40_45'), (45, 50, 'L45_50'), (50, 55, 'L50_55'), (55, 60, 'L55_60'), (60, 65, 'L60_65'), (65, 200, 'L65p')]
for lo, hi, nm in BINS: d[nm] = ((d.L >= lo) & (d.L < hi)).astype(float)
d['ldist'] = np.log(d.dist21.clip(5, 3000))
major = d.v24_21 >= 20000
for lo, hi, nm in [(0, 25, 'maj_0_25'), (25, 50, 'maj_25_50'), (50, 100, 'maj_50_100'), (100, 200, 'maj_100_200')]: d[nm] = (major & (d.dist21 >= lo) & (d.dist21 < hi)).astype(float)
MJ = ['maj_0_25', 'maj_25_50', 'maj_50_100', 'maj_100_200']
def dummies(s, pre): return pd.get_dummies(s.fillna(-1).astype(int), prefix=pre, drop_first=True, dtype=np.float32)
D = pd.concat([dummies(d.yq, 'yq'), dummies(d.house_kouzou, 'kz'), dummies(d.madori_kind_all, 'mk'), dummies(d.madori_number_all.clip(0, 6), 'mn')], axis=1); d = pd.concat([d.reset_index(drop=True), D.reset_index(drop=True)], axis=1)
CTRL = ['larea', 'age', 'age2', 'floor', 'floors', 'top', 'first', 'lwalk', 'bus', 'new'] + ([] if MODE == 'sale' else ['apt']) + list(D.columns)
def feols(df, y, X, fe, cl='muni', min_cell=2):
    z = df[list(dict.fromkeys([y, fe, cl] + X))].dropna(); z = z[z.groupby(fe)[y].transform('size') >= min_cell]
    if len(z) < 200: return pd.DataFrame({'b': [], 'se': []}), len(z), 0, 0
    g = pd.factorize(z[fe])[0]; ng = g.max() + 1; cnt = np.bincount(g, minlength=ng)
    def dm(v): return (v - (np.bincount(g, weights=v, minlength=ng) / cnt)[g])
    Y = dm(z[y].values.astype(float)); XX = np.empty((len(z), len(X)), dtype=np.float32)
    for j, c in enumerate(X): XX[:, j] = dm(z[c].values.astype(float))
    keep = XX.std(0) > 1e-7; XX = XX[:, keep]; names = [c for c, k in zip(X, keep) if k]; k = XX.shape[1]
    XtX = np.zeros((k, k)); Xty = np.zeros(k); CH = 400000
    for i in range(0, len(z), CH): x = XX[i:i + CH].astype(np.float64); XtX += x.T @ x; Xty += x.T @ Y[i:i + CH]
    A = np.linalg.pinv(XtX); b = A @ Xty; e = np.concatenate([Y[i:i + CH] - XX[i:i + CH].astype(np.float64) @ b for i in range(0, len(z), CH)])
    c = pd.factorize(z[cl])[0]; nc = c.max() + 1; Sc = np.column_stack([np.bincount(c, weights=XX[:, j].astype(np.float64) * e, minlength=nc) for j in range(k)])
    Vc = A @ (Sc.T @ Sc) @ A * nc / max(nc - 1, 1); se = np.sqrt(np.diag(Vc))
    return pd.DataFrame({'b': b, 'se': se}, index=names), len(z), ng, nc
def show(title, res, keys):
    r, n, ng, nc = res; P(f'\n--- {title} | N={n} 群={ng} クラスタ（市区町村）={nc}')
    for k in keys:
        if k in r.index: P(f'  {k:14s} {100*r.b[k]:8.3f}%  (SE {100*r.se[k]:.3f})')

P('=== 本研究 南向きの表示と実際の日照（label_J）===')
if not os.path.exists(f'{W}/plateau_match.parquet'):
    P('plateau_match.parquet がありません（04_plateau.py を実行した作業フォルダで実行してください）'); out.close(); sys.exit()
pm = pd.read_parquet(f'{W}/plateau_match.parquet'); pm = pm[['bid', 'gid'] + [c for c in pm.columns if c in ('max1', 'mean1')]]
wp = d.merge(pm, on='bid', how='inner'); wp = wp[wp.window_angle.between(1, 8)].reset_index(drop=True)
P('PLATEAUの建物に対応づいた住戸×年（窓の向きあり）:', len(wp))
files = sorted(glob.glob(os.path.join(PS, '*_sunJ.parquet')))
if not files: P('*_sunJ.parquet が見つかりません:', PS); out.close(); sys.exit()
need = set(wp.gid.unique()); T = pd.concat([t[t.gid.isin(need)] for t in (pd.read_parquet(f) for f in files)], ignore_index=True).drop_duplicates('gid').set_index('gid')
P('日照の表:', len(files), 'ファイル／標本の建物', len(need), '／日照の値がある建物', len(T))
wp = wp[wp.gid.isin(T.index)].reset_index(drop=True); ii = np.arange(len(wp))
wa = wp.window_angle.astype(int).values; fl = wp.room_kaisuu.values.astype(float)
hj = np.select([~np.isfinite(fl), fl <= 1, fl <= 2, fl <= 3, fl <= 4, fl <= 5, fl <= 7, fl <= 10, fl <= 14], [1, 0, 1, 2, 3, 4, 5, 6, 7], 8).astype(int); wp['hj'] = hj
def unit_val(key, dirs=None):
    """各住戸の、指定した向き（既定は窓の向き）・階に応じた高さの値"""
    dk = wa if dirs is None else np.full(len(wp), dirs)
    A = np.full((len(wp), 8, 9), np.nan, dtype=np.float32); Tg = T.reindex(wp.gid.values)
    for k in range(1, 9):
        for j in range(9):
            c = f'{key}_d{k}_h{j}'
            if c in Tg: A[:, k - 1, j] = Tg[c].values
    # 高さ：その高さに値がなければ下の高さの値
    for j in range(1, 9): A[:, :, j] = np.where(np.isnan(A[:, :, j]), A[:, :, j - 1], A[:, :, j])
    v = A[ii, dk - 1, hj]; nb = np.nanmean(np.column_stack([A[ii, (dk - 2) % 8, hj], A[ii, dk % 8, hj]]), axis=1)
    return np.where(np.isfinite(v), v, nb), np.isfinite(v)
wp['sun'], own = unit_val('sun'); wp['eqx'], _ = unit_val('eqx'); wp['wst'], _ = unit_val('wst')
wp['sunS'], _ = unit_val('sun', 5)   # 同じ建物・同じ高さの南面の日照（偽薬用）
P('窓の向きの外壁面そのものの値がある住戸×年:', int(own.sum()), '／両隣の方位で補った:', int((~own & wp.sun.notna()).sum()), '／値なし:', int(wp.sun.isna().sum()))
wp = wp[wp.sun.notna()].reset_index(drop=True); wa = wp.window_angle.astype(int).values; fl = wp.room_kaisuu.values.astype(float)
OD = pd.get_dummies(wp.window_angle.astype(int), prefix='wa', drop_first=True, dtype=np.float32)
FD = pd.get_dummies(wp.room_kaisuu.clip(0, 25).fillna(-1).astype(int), prefix='fl', drop_first=True, dtype=np.float32)
wp = pd.concat([wp, OD, FD], axis=1)
CB = ['larea', 'top', 'first'] + [c for c in wp.columns if c.startswith(('yq_', 'mk_', 'mn_'))] + list(OD.columns) + list(FD.columns)
SB = [(0, 0.001, 'J0'), (0.001, 1, 'J0_1'), (1, 2, 'J1_2'), (2, 4, 'J2_4'), (4, 99, 'J4p')]; SN = [nm for _, _, nm in SB[1:]]
for lo, hi, nm in SB: wp[nm] = ((wp.sun >= lo) & (wp.sun < hi)).astype(float)
DN = ['北', '北東', '東', '南東', '南', '南西', '西', '北西']; south = np.isin(wa, [4, 5, 6]); north = np.isin(wa, [8, 1, 2])
FG = [(-99, 1, '1階'), (2, 2, '2階'), (3, 3, '3階'), (4, 5, '4〜5階'), (6, 10, '6〜10階'), (11, 999, '11階以上')]


grp = np.where(south, 'S', np.where(np.isin(wa, [3, 7]), 'EW', 'N'))
sv = wp.sun.values
for nm, m in [('EW', grp == 'EW'), ('S_0', (grp == 'S') & (sv < 0.001)), ('S_0_2', (grp == 'S') & (sv >= 0.001) & (sv < 2)), ('S_2_4', (grp == 'S') & (sv >= 2) & (sv < 4)), ('S_4p', (grp == 'S') & (sv >= 4))]: wp[nm] = m.astype(float)
KN = ['EW', 'S_0', 'S_0_2', 'S_2_4', 'S_4p']
CBK = [c for c in CB if not c.startswith('wa_')]
P('\n===== K0. 件数（住戸×年）=====')
P(' ', {k: int(wp[k].sum()) for k in KN}, '北〜北東・北西（基準）', int((grp == 'N').sum()))
P('\n===== K1. 同じ建物の中：北向き（基準）と比べた東西向き・南向き（南向きは冬至の日照で4区分）=====')
show('K1a 全住戸', feols(wp, 'y', KN + CBK, 'bid'), KN)
both = wp.groupby('bid').apply(lambda g: (g.S_0 + g.S_0_2 + g.S_2_4 + g.S_4p).max() > 0 and (g.EW + g.S_0 + g.S_0_2 + g.S_2_4 + g.S_4p).min() == 0).rename('both')
wb = wp[wp.bid.map(both).fillna(False).astype(bool)]
show('K1b 南向きと北向きの両方の募集がある建物だけ', feols(wb, 'y', KN + CBK, 'bid'), KN)
for lab, m in [('1〜2階', fl <= 2), ('3〜5階', (fl >= 3) & (fl <= 5)), ('6階以上', fl >= 6)]:
    show(f'K1c {lab}', feols(wp[m], 'y', KN + CBK, 'bid'), KN)
P('\n===== K2. 日照ゼロの南向きと、日照4時間以上の南向きの差（K1aの係数の差）=====')
r, n, ng, nc = feols(wp, 'y', KN + CBK, 'bid')
if 'S_4p' in r.index and 'S_0' in r.index: P(f'  S_4p − S_0 = {100*(r.b.S_4p - r.b.S_0):.3f}%（標準誤差は共分散を入れていない概算: {100*np.hypot(r.se.S_4p, r.se.S_0):.3f}）')
P('\n===== K3. 掲載期間（日数、対数）：日照の多い住戸は早く決まるか（同じ建物の中）=====')
if 'pub_end_date' in wp:
    wp['days'] = (pd.to_datetime(wp.pub_end_date, errors='coerce') - wp.start).dt.days; wq = wp[wp.days.between(1, 365)].copy(); wq['ldays'] = np.log(wq.days)
    show('K3a 冬至の日照 1時間あたり', feols(wq, 'ldays', ['sun', 'y'] + CB, 'bid'), ['sun', 'y'])
    show('K3b 南向き×日照の区分', feols(wq, 'ldays', KN + ['y'] + CBK, 'bid'), KN + ['y'])
else: P('  掲載終了日の列（pub_end_date）がないため省略')
P('\n完了。この label_J.txt を返送してください。'); out.close()
