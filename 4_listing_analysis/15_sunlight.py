# -*- coding: utf-8 -*-
# Winter-solstice sunlight of each apartment and asking rent: within-building models, placebo test, and stronger adjustments.
"""本研究 実現性の確認：住戸ごとの冬至の日照時間（PLATEAU LOD1で計算）と家賃。
使い方: python src/15_sunlight.py work_tokyo sunJ plateauH
        python src/15_sunlight.py work_osaka sunJ plateauH
  1つ目は 04_plateau.py を実行した作業フォルダ、2つ目は tokyo23_sunJ.parquet と osaka_sunJ.parquet を置いたフォルダ、
  3つ目（省略可）は本研究の高さ別の騒音 *_bldgH.parquet のフォルダ（騒音の調整に使う）。
出力: 作業フォルダの sun_J.txt（これを返送してください）。集計表だけで、個々の物件の情報は含みません。
日照: 住戸の窓の向き（8方位）の外壁面、住戸の階に応じた高さ（13_floor_noise.py と同じ区分）の、冬至8〜16時の直達日照時間（時間/日）。
  その向きの外壁面がない場合は両隣の方位の平均、その高さに値がない場合（建物の高さを超える）は下の高さの値を使う。"""
import sys, os, numpy as np, pandas as pd
import glob
W = sys.argv[1]; PS = sys.argv[2]; PH = sys.argv[3] if len(sys.argv) > 3 else None; out = open(f'{W}/sun_J.txt', 'w', encoding='utf-8')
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

P('=== 本研究 住戸ごとの日照と家賃（sun_J）===')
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

P('\n===== J0. 住戸の冬至の日照時間（時間/日、住戸×年）=====')
P('  窓の向き別：平均（中央値）［件数］')
for k in range(1, 9):
    v = wp.sun.values[wa == k]
    if len(v): P(f'  {DN[k-1]:4s} {v.mean():.2f}（{np.median(v):.2f}）［{len(v)}］')
P('  南東〜南西向きの階別：平均（中央値）［件数］、0時間の割合')
for lo, hi, nm in FG:
    m = south & (fl >= lo) & (fl <= hi); v = wp.sun.values[m]
    if len(v): P(f'  {nm:8s} {v.mean():.2f}（{np.median(v):.2f}）［{len(v)}］ 0時間 {100*(v < 0.001).mean():.0f}%')
g = wp[south].groupby('bid').agg(n=('sun', 'size'), lo=('sun', 'min'), hi=('sun', 'max')); g = g[g.n >= 2]; r = g.hi - g.lo
P(f'  同じ建物で南東〜南西向きの住戸が2件以上ある建物 {len(g)} 棟：日照の差（最大−最小）中央値 {r.median():.2f}、四分位 {r.quantile(.25):.2f}〜{r.quantile(.75):.2f}、1時間以上の差がある建物 {int((r >= 1).sum())}')
P('  区分ごとの住戸×年:', {nm: int(wp[nm].sum()) for _, _, nm in SB})
P('  相関（冬至と春分）:', round(float(np.corrcoef(wp.sun, wp.eqx)[0, 1]), 3), '（冬至と夏の西日）:', round(float(np.corrcoef(wp.sun, wp.wst)[0, 1]), 3))

P('\n===== J1. 同じ建物の中（建物固定効果）：窓の向き・階をダミーで調整 =====')
show('J1a 冬至の日照 1時間あたり', feols(wp, 'y', ['sun'] + CB, 'bid'), ['sun'])
show('J1b 冬至の日照の区分（基準=0時間）', feols(wp, 'y', SN + CB, 'bid'), SN)
show('J1c 南東〜南西向きの住戸だけ 1時間あたり', feols(wp[south], 'y', ['sun'] + CB, 'bid'), ['sun'])
show('J1d 南東〜南西向きの住戸だけ 区分', feols(wp[south], 'y', SN + CB, 'bid'), SN)
show('J1e 南東〜南西向きの住戸だけ 1時間あたり（建物クラスタ）', feols(wp[south], 'y', ['sun'] + CB, 'bid', cl='bid'), ['sun'])
P('\n  参考：向きのダミー（基準=北）だけのときの南向き、日照を入れたときの南向き')
show('J1f 向きのみ', feols(wp, 'y', CB, 'bid'), ['wa_4', 'wa_5', 'wa_6'])
show('J1g 向き＋日照', feols(wp, 'y', ['sun'] + CB, 'bid'), ['sun', 'wa_4', 'wa_5', 'wa_6'])

P('\n===== J2. 強い調整：階×窓の向きのダミー（都市全体で平均的な「上の階ほど日が当たる」を除く）=====')
wp['fxw'] = wp.room_kaisuu.clip(0, 15).fillna(-1).astype(int).astype(str) + '_' + wp.window_angle.astype(int).astype(str)
FX = pd.get_dummies(wp.fxw, prefix='fx', drop_first=True, dtype=np.float32); wq = pd.concat([wp, FX], axis=1)
CB2 = [c for c in CB if not c.startswith(('wa_', 'fl_'))] + list(FX.columns)
show('J2a 冬至の日照 1時間あたり', feols(wq, 'y', ['sun'] + CB2, 'bid'), ['sun'])
show('J2b 区分', feols(wq, 'y', SN + CB2, 'bid'), SN)
del wq, FX

P('\n===== J3. 偽薬：北〜北東・北西向きの住戸に、同じ建物・同じ高さの南面の日照を当てる（関連がなければ0）=====')
wp['sunSx'] = wp.sunS
show('J3a 北向きの住戸 × 南面の日照 1時間あたり', feols(wp[north & wp.sunS.notna()], 'y', ['sunSx'] + CB, 'bid'), ['sunSx'])
show('J3b 参考：南東〜南西向きの住戸 × 南面の日照', feols(wp[south & wp.sunS.notna()], 'y', ['sunSx'] + CB, 'bid'), ['sunSx'])

P('\n===== J4. 近所どうし（約250 m四方、建物の違いも含む）=====')
CBX = CB + ['age', 'age2', 'floors', 'lwalk', 'bus', 'new'] + [c for c in wp.columns if c.startswith('kz_')] + ([] if MODE == 'sale' else ['apt'])
show('J4a 冬至の日照 1時間あたり（250 m四方）', feols(wp, 'y', ['sun'] + CBX, 'mesh250'), ['sun'])
show('J4b 区分（250 m四方）', feols(wp, 'y', SN + CBX, 'mesh250'), SN)

P('\n===== J5. 季節：春分の日照、夏の西日（同じ建物の中）=====')
show('J5a 春分6〜18時 1時間あたり', feols(wp, 'y', ['eqx'] + CB, 'bid'), ['eqx'])
show('J5b 冬至＋夏至14〜18時の西日', feols(wp, 'y', ['sun', 'wst'] + CB, 'bid'), ['sun', 'wst'])

if PH:
    P('\n===== J6. 騒音（外壁面×階の高さ、本研究）で調整 =====')
    fh = sorted(glob.glob(os.path.join(PH, '*_bldgH.parquet')))
    if fh:
        TH = pd.concat([t[t.gid.isin(set(wp.gid))] for t in (pd.read_parquet(f) for f in fh)], ignore_index=True).drop_duplicates('gid').set_index('gid').reindex(wp.gid.values)
        ii = np.arange(len(wp)); hj = wp.hj.values
        LH = np.full((len(wp), 8, 9), np.nan)
        for k in range(1, 9):
            for j in range(9):
                c = f'L1_dir{k}_h{j}'
                if c in TH: LH[:, k - 1, j] = 10 ** (TH[c].values / 10)
        E = LH[ii, wa - 1, hj]; nb = np.nanmean(np.column_stack([LH[ii, (wa - 2) % 8, hj], LH[ii, wa % 8, hj]]), axis=1); E = np.where(np.isfinite(E), E, nb)
        wp['LuH'] = 10 * np.log10(E)
        for lo, hi, nm in [(50, 55, 'H50_55'), (55, 60, 'H55_60'), (60, 65, 'H60_65'), (65, 200, 'H65p')]: wp[nm] = ((wp.LuH >= lo) & (wp.LuH < hi)).astype(float)
        HN = ['H50_55', 'H55_60', 'H60_65', 'H65p']; wn = wp[wp.LuH.notna()]
        P('  騒音の値がある住戸×年:', len(wn), '／日照と騒音の相関:', round(float(np.corrcoef(wn.sun, wn.LuH)[0, 1]), 3))
        show('J6a 日照のみ（同じ標本）', feols(wn, 'y', ['sun'] + CB, 'bid'), ['sun'])
        show('J6b 日照＋騒音の区分', feols(wn, 'y', ['sun'] + HN + CB, 'bid'), ['sun'] + HN)
    else: P('  *_bldgH.parquet が見つかりません:', PH)
P('\n完了。この sun_J.txt を返送してください。'); out.close()
