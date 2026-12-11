# -*- coding: utf-8 -*-
# Common sample and main models for one city, with standard errors clustered by municipality and by approximately 250-m grid cell.
"""本研究 第16版：7都市で同じ式（表1〜3と掲載期間の主な式）を推定し、都市を併合するための結果を出す。
使い方: python src/30_core7.py work_tokyo sunJ plateauH openH 東京
  （28_openness.py と同じ4つのフォルダに、出力の見出しの都市名を加えます。29_run7.py から自動で呼ばれます）
出力: 作業フォルダの core7_J.txt（これを返送してください）。集計表だけで、個々の物件の情報は含みません。
どの式も、表2と同じ共通標本（家賃・掲載期間・日照・騒音・開け具合がそろう住戸×年）、同じ建物の中（建物固定効果）。
標準誤差は250 m四方のクラスタと市区町村のクラスタの両方を出します（RESULT行：都市,式,項目,係数%,SE 250 m,SE 区,N,建物）。"""
import sys, os, glob, numpy as np, pandas as pd, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jload import load
warnings.filterwarnings('ignore')
W, PS, PH, PO, CITY = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
out = open(f'{W}/core7_J.txt', 'w', encoding='utf-8')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); out.write(s + '\n'); out.flush()
P(f'=== 本研究 7都市の共通の式（core7_J）: {CITY} ===')
wp, CB, CBK, KN, HN = load(W, PS, PH, P)
if not HN: P('騒音の表がないため実行できません（3つ目に plateauH のフォルダを指定してください）'); out.close(); sys.exit(1)
wp = wp[wp.ldays.notna()].reset_index(drop=True)
wp['L10'] = (wp.LuH.clip(lower=40) - 40) / 10
WA = [c for c in CB if c.startswith('wa_')]; BASE = [c for c in CB if not c.startswith('wa_')]
fs = sorted(glob.glob(os.path.join(PO, '*_openH.parquet')))
if not fs: P('*_openH.parquet が見つかりません:', PO); out.close(); sys.exit(1)
need = set(wp.gid); T = pd.concat([t[t.gid.isin(need)] for t in (pd.read_parquet(f) for f in fs)], ignore_index=True).drop_duplicates('gid').set_index('gid').reindex(wp.gid.values)
ii = np.arange(len(wp)); wa = wp.window_angle.astype(int).values; hj = wp.hj.values.astype(int)
def unit(key):
    A = np.full((len(wp), 8, 9), np.nan, dtype=np.float32)
    for k in range(1, 9):
        for j in range(9):
            c = f'{key}_d{k}_h{j}'
            if c in T: A[:, k - 1, j] = T[c].values
    for j in range(1, 9): A[:, :, j] = np.where(np.isnan(A[:, :, j]), A[:, :, j - 1], A[:, :, j])
    v = A[ii, wa - 1, hj]; nb = np.nanmean(np.column_stack([A[ii, (wa - 2) % 8, hj], A[ii, wa % 8, hj]]), axis=1)
    return np.where(np.isfinite(v), v, nb)
wp['fd'] = unit('fd'); wp['opn'] = unit('opn')
n0 = len(wp); wp = wp[wp.fd.notna() & wp.opn.notna()].reset_index(drop=True)
wp['opn10'] = wp.opn * 10
for lo, hi, nm in [(0, 10, 'F0_10'), (10, 30, 'F10_30'), (30, 100, 'F30_100'), (100, 299.5, 'F100_300'), (299.5, 1e9, 'F300')]: wp[nm] = ((wp.fd >= lo) & (wp.fd < hi)).astype(float)
FB = ['F10_30', 'F30_100', 'F100_300', 'F300']; OP = FB + ['opn10']
P('共通標本の住戸×年', len(wp), f'（開け具合の値なしで除いた {n0 - len(wp)}）／建物', wp.bid.nunique(), '／市区町村', wp.muni.nunique(), '／250 m四方', wp.mesh250.nunique())
P(f'SAMPLE,{CITY},{len(wp)},{wp.bid.nunique()},{wp.muni.nunique()},{wp.mesh250.nunique()}')

# ---- 記述（表1）----
P('\n===== 記述：騒音の区分ごと（窓の外壁面・所在階の高さの値）=====')
cut = pd.cut(wp.LuH, [-1, 50, 55, 60, 65, 200], right=False, labels=['L_50', 'L50_55', 'L55_60', 'L60_65', 'L65p'])
south = wp.window_angle.isin([4, 5, 6]).values
for lab, m in [('all', np.ones(len(wp), bool)), ('south', south)]:
    for k in cut.cat.categories:
        q = wp[m & (cut == k).values]
        if len(q): P(f'DESC,{CITY},{lab},{k},{len(q)},{q.sun.mean():.4f},{q.sun.median():.4f},{q.fd.median():.2f},{q.opn.mean():.4f},{q.y.mean():.5f}')
def wdm(v): return wp[v] - wp.groupby('bid')[v].transform('mean')
for a, b in [('LuH', 'sun'), ('LuH', 'opn'), ('sun', 'opn')]:
    P(f'CORR,{CITY},{a},{b},{np.corrcoef(wp[a], wp[b])[0, 1]:.4f},{np.corrcoef(wdm(a).fillna(0), wdm(b).fillna(0))[0, 1]:.4f}')
P(f'SHARE,{CITY},L65p,{float((wp.LuH >= 65).mean()):.5f},L60_65,{float(((wp.LuH >= 60) & (wp.LuH < 65)).mean()):.5f},south,{float(south.mean()):.5f},S_0,{float(wp.S_0.mean()):.5f}')

# ---- 推定：係数1回、クラスタ2通り ----
def feols2(df, y, X, fe='bid', min_cell=2):
    z = df[list(dict.fromkeys([y, fe, 'mesh250', 'muni'] + X))].dropna(); z = z[z.groupby(fe)[y].transform('size') >= min_cell]
    if len(z) < 200: return None
    g = pd.factorize(z[fe])[0]; ng = g.max() + 1; cnt = np.bincount(g, minlength=ng)
    def dm(v): return (v - (np.bincount(g, weights=v, minlength=ng) / cnt)[g])
    Y = dm(z[y].values.astype(float)); XX = np.empty((len(z), len(X)), dtype=np.float32)
    for j, c in enumerate(X): XX[:, j] = dm(z[c].values.astype(float))
    keep = XX.std(0) > 1e-7; XX = XX[:, keep]; names = [c for c, k in zip(X, keep) if k]; k = XX.shape[1]
    XtX = np.zeros((k, k)); Xty = np.zeros(k); CH = 400000
    for i in range(0, len(z), CH): x = XX[i:i + CH].astype(np.float64); XtX += x.T @ x; Xty += x.T @ Y[i:i + CH]
    A = np.linalg.pinv(XtX); b = A @ Xty; e = np.concatenate([Y[i:i + CH] - XX[i:i + CH].astype(np.float64) @ b for i in range(0, len(z), CH)])
    se = {}
    for cl in ('mesh250', 'muni'):
        c = pd.factorize(z[cl])[0]; nc = c.max() + 1; Sc = np.column_stack([np.bincount(c, weights=XX[:, j].astype(np.float64) * e, minlength=nc) for j in range(k)])
        se[cl] = np.sqrt(np.diag(A @ (Sc.T @ Sc) @ A * nc / max(nc - 1, 1)))
    return pd.DataFrame({'b': b, 's250': se['mesh250'], 'smuni': se['muni']}, index=names), len(z), ng
def run(tag, df, y, X, keys):
    r = feols2(df, y, X + BASE)
    if r is None: P(f'--- {tag} | 標本が少なすぎます'); return
    r, n, ng = r; P(f'--- {tag} | N={n} 建物={ng}')
    for k in keys:
        if k in r.index:
            P(f'  {k:9s} {100*r.b[k]:8.3f}%  (SE 250 m {100*r.s250[k]:.3f} ／ 区 {100*r.smuni[k]:.3f})')
            P(f'RESULT,{CITY},{tag.split()[0]},{k},{100*r.b[k]:.4f},{100*r.s250[k]:.4f},{100*r.smuni[k]:.4f},{n},{ng}')
EX = ['sun'] + HN; KEYW = WA
P('\n===== 募集家賃（対数）=====')
run('R1 窓の向き＋日照', wp, 'y', WA + ['sun'], KEYW + ['sun'])
run('R2 窓の向き＋騒音の区分', wp, 'y', WA + HN, KEYW + HN)
run('R3 窓の向き＋日照＋騒音の区分（表2の同時）', wp, 'y', WA + EX, KEYW + EX)
run('R4 R3＋開け具合（主）', wp, 'y', WA + EX + OP, KEYW + EX + OP)
run('R5 窓の向き＋日照＋騒音10 dBあたり', wp, 'y', WA + ['sun', 'L10'], KEYW + ['sun', 'L10'])
run('R6 R5＋開け具合', wp, 'y', WA + ['sun', 'L10'] + OP, KEYW + ['sun', 'L10'] + OP)
q = wp[wp.fd >= 30]; run('R7 R4で前が30 m以上開けた住戸だけ', q, 'y', WA + EX + ['opn10'], KEYW + EX + ['opn10'])
P('\n===== 南向きを日照で分けた群（基準＝北・北東・北西、表3）=====')
run('K1 表示と実際（日照の群のみ）', wp, 'y', KN, KN)
run('K2 K1＋騒音の区分＋開け具合', wp, 'y', KN + HN + OP, KN + HN + OP)
P('\n===== 広告掲載期間（日数の対数）、募集家賃を調整 =====')
run('D1 窓の向き＋日照＋騒音の区分', wp, 'ldays', WA + EX + ['y'], KEYW + EX)
run('D2 D1＋開け具合（主）', wp, 'ldays', WA + EX + OP + ['y'], KEYW + EX + OP)
run('D3 D2で騒音10 dBあたり', wp, 'ldays', WA + ['sun', 'L10'] + OP + ['y'], KEYW + ['sun', 'L10'] + OP)
run('D4 表示と実際＋騒音の区分＋開け具合', wp, 'ldays', KN + HN + OP + ['y'], KN + HN + OP)
P('\n完了。この core7_J.txt を返送してください。'); out.close()
