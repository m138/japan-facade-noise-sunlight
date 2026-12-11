# -*- coding: utf-8 -*-
# Mentions of sunlight or daylight in listings compared with the calculated sunlight, asking rent, and listing duration.
"""本研究 ステップ2：広告の日当たりの記載（17_tags_extract.py の tags.parquet）と、計算した日照・家賃・掲載期間。
使い方: python src/18_tags_regress.py work_tokyo sunJ plateauH
        python src/18_tags_regress.py work_osaka sunJ plateauH
  1つ目は 04_plateau.py を実行した作業フォルダ、2つ目は tokyo23_sunJ.parquet と osaka_sunJ.parquet を置いたフォルダ、
  3つ目（省略可）は本研究の高さ別の騒音 *_bldgH.parquet のフォルダ（騒音の調整に使う）。
出力: 作業フォルダの tags_J.txt（これを返送してください）。集計表だけで、個々の物件の情報は含みません。
日照: 住戸の窓の向き（8方位）の外壁面、住戸の階に応じた高さ（13_floor_noise.py と同じ区分）の、冬至8〜16時の直達日照時間（時間/日）。
  その向きの外壁面がない場合は両隣の方位の平均、その高さに値がない場合（建物の高さを超える）は下の高さの値を使う。"""
import sys, os, numpy as np, pandas as pd
import glob
W = sys.argv[1]; PS = sys.argv[2]; PH = sys.argv[3] if len(sys.argv) > 3 else None; out = open(f'{W}/tags_J.txt', 'w', encoding='utf-8')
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

P('=== 本研究 広告の日当たりの記載と計算した日照（tags_J）===')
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

if not os.path.exists(f'{W}/tags.parquet'): P('tags.parquet がありません。先に 17_tags_extract.py を実行してください'); out.close(); sys.exit()
KEY = ['building_id', 'unit_id', 'pub_start_date', 'pub_end_date', 'money_room', 'house_area', 'room_kaisuu', 'window_angle']
TG = pd.read_parquet(f'{W}/tags.parquet').drop_duplicates(KEY)
n0_ = len(wp); wp = wp.merge(TG, on=KEY, how='left'); P('記載の表と突き合わせた住戸×年', int(wp.t_sun.notna().sum()), '／', len(wp), '（結合前', n0_, '）')
# 計算した日照と最も強く結びつくコードを探す（同じ向き・階の区分の中で、日照4時間以上と0時間の記載率の差）
import re as _re, collections as _co
SPL = _re.compile(r'[,、;；|/／\s:]+'); RC = [c for c in wp.columns if c.startswith('raw_')]
sth_ = np.isin(wp.window_angle.astype(int), [4, 5, 6]); hi_ = ((wp.sun >= 4) & sth_).values; lo_ = ((wp.sun < 0.001) & sth_).values; cnt = _co.Counter(); chi = _co.Counter(); clo = _co.Counter()   # 南東〜南西向きの中で比べる; cnt = _co.Counter(); chi = _co.Counter(); clo = _co.Counter()
for c in RC:
    for v, h_, l_ in zip(wp[c].fillna('').values, hi_, lo_):
        tk = set(c + ':' + t for t in SPL.split(v) if 0 < len(t) <= 12); cnt.update(tk)
        if h_: chi.update(tk)
        if l_: clo.update(tk)
nh, nl = max(hi_.sum(), 1), max(lo_.sum(), 1)
R_ = sorted(((chi[t] / nh - clo[t] / nl, t, n) for t, n in cnt.items() if n >= 1000), reverse=True)
P('\n===== T00. 南東〜南西向きの住戸で、日照4時間以上と0時間の記載率の差が大きい語句（上位15、出現1,000件以上）=====')
for dlt, t, n in R_[:15]: P(f'  {t}  件数 {n}  4時間以上 {100*chi[t]/nh:.1f}% ／0時間 {100*clo[t]/nl:.1f}% ／差 {100*dlt:+.1f}ポイント')
for j, (_, t, _) in enumerate(R_[:3]):
    c, tok = t.split(':', 1); wp[f'r{j+1}'] = wp[c].fillna('').map(lambda v, tok=tok: int(tok in set(SPL.split(v)))).astype(float)
P('  r1〜r3 として使うコード:', [t for _, t, _ in R_[:3]])
F = [c for c in wp.columns if c.startswith(('t_', 'code')) or c in ('r1', 'r2', 'r3')]
for c in F: wp[c] = wp[c].fillna(0).astype(float)
grp = np.where(np.isin(wp.window_angle.astype(int), [4, 5, 6]), 'S', np.where(np.isin(wp.window_angle.astype(int), [3, 7]), 'EW', 'N')); sv = wp.sun.values; fl = wp.room_kaisuu.values.astype(float)
for nm, m in [('EW', grp == 'EW'), ('S_0', (grp == 'S') & (sv < 0.001)), ('S_0_2', (grp == 'S') & (sv >= 0.001) & (sv < 2)), ('S_2_4', (grp == 'S') & (sv >= 2) & (sv < 4)), ('S_4p', (grp == 'S') & (sv >= 4))]: wp[nm] = m.astype(float)
KN = ['EW', 'S_0', 'S_0_2', 'S_2_4', 'S_4p']; CBK = [c for c in CB if not c.startswith('wa_')]
P('\n===== T0. 記載の割合（%、住戸×年）=====')
P('  行=窓の向きと冬至の日照、列=', F)
rows = [('北〜北東・北西', grp == 'N'), ('東・西', grp == 'EW'), ('南向き 日照0', wp.S_0 == 1), ('南向き 0〜2時間', wp.S_0_2 == 1), ('南向き 2〜4時間', wp.S_2_4 == 1), ('南向き 4時間以上', wp.S_4p == 1), ('全体', np.ones(len(wp), bool))]
for lab, m in rows: P(f'  {lab:14s} [{int(m.sum())}] ' + '  '.join(f'{c} {100*wp[c].values[m].mean():.1f}' for c in F))
P('\n===== T1. 記載は計算した日照と合うか（線形確率、1時間あたりの記載の割合の差、%ポイント）=====')
for c in F:
    wp['_t'] = wp[c]
    show(f'T1 {c}：同じ建物の中（向き・階を調整）', feols(wp, '_t', ['sun'] + CB, 'bid'), ['sun'])
    show(f'T1 {c}：近所どうし（250 m四方）', feols(wp, '_t', ['sun'] + CB + ['age', 'age2', 'floors', 'lwalk'], 'mesh250'), ['sun'])
P('\n===== T2. 家賃：記載と日照（同じ建物の中）=====')
for c in F:
    wp['tg'] = wp[c]
    show(f'T2a {c}のみ', feols(wp, 'y', ['tg'] + CB, 'bid'), ['tg'])
    show(f'T2b {c}＋日照', feols(wp, 'y', ['tg', 'sun'] + CB, 'bid'), ['tg', 'sun'])
c0 = 't_sun'; wp['tg'] = wp[c0]
show('T2c 南向き×日照の区分＋日当たりの記載', feols(wp, 'y', KN + ['tg'] + CBK, 'bid'), KN + ['tg'])
for lab, m in [('記載なし', wp.tg == 0), ('記載あり', wp.tg == 1)]: show(f'T2d {lab}の住戸だけ：南向き×日照の区分', feols(wp[m], 'y', KN + CBK, 'bid'), KN)
P('\n===== T3. 掲載期間（日数の対数、同じ建物の中）=====')
if 'pub_end_date' in wp:
    wp['days'] = (pd.to_datetime(wp.pub_end_date, errors='coerce') - wp.start).dt.days; wq = wp[wp.days.between(1, 365)].copy(); wq['ldays'] = np.log(wq.days)
    show('T3a 日当たりの記載＋日照＋家賃', feols(wq, 'ldays', ['tg', 'sun', 'y'] + CB, 'bid'), ['tg', 'sun', 'y'])
    show('T3b 南向き×日照の区分＋記載＋家賃', feols(wq, 'ldays', KN + ['tg', 'y'] + CBK, 'bid'), KN + ['tg', 'y'])
P('\n完了。この tags_J.txt を返送してください。'); out.close()
