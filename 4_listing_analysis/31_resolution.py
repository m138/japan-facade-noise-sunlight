# -*- coding: utf-8 -*-
# Comparison of spatial resolutions: one value per building, the window façade at 4 m, and the window façade at the height of the floor.
"""本研究 第17版：空間解像度の比較（建物単位 → 窓の方位の外壁・4 m → 窓の方位の外壁・所在階の高さ）。
使い方: python src/31_resolution.py work_tokyo sunJ plateauH openH 東京
  （30_core7.py と同じ4つのフォルダと都市名。29_run7.py --res から7都市まとめて自動で呼ばれます）
出力: 作業フォルダの res_J.txt（これを返送してください）。集計値と回帰係数だけで、個々の物件の情報は含みません。
標本は 30_core7.py と同じ共通標本（表2：家賃・掲載期間・日照・騒音・開け具合がそろう住戸×年）。
比べる値
  騒音  A0 建物の位置の値（従来の2次元の推計、L21）
        B0 建物の外壁の最大値・4 m・建物による遮蔽なし（max0_h1）
        B1 建物の外壁の最大値・4 m・遮蔽あり（max1_h1）
        B2 建物の外壁のエネルギー平均・4 m・遮蔽あり（mean1_h1）
        C  窓の方位の外壁・4 m（L1_dir{窓}_h1）
        D  窓の方位の外壁・所在階の高さ（本文の値）
  日照  B1 建物で最も長い外壁・4 m、B2 建物の外壁の平均・4 m、BS 建物の南面・4 m、C 窓の方位・4 m、D 窓の方位・所在階（本文の値）
  開け具合（回帰のみ） C 窓の方位・4 m、D 窓の方位・所在階"""
import sys, os, glob, numpy as np, pandas as pd, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jload import load
warnings.filterwarnings('ignore')
W, PS, PH, PO, CITY = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
out = open(f'{W}/res_J.txt', 'w', encoding='utf-8')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); out.write(s + '\n'); out.flush()
P(f'=== 本研究 空間解像度の比較（res_J）: {CITY} ===')
wp, CB, CBK, KN, HN = load(W, PS, PH, P)
if not HN: P('騒音の表がないため実行できません（3つ目に plateauH のフォルダを指定してください）'); out.close(); sys.exit(1)
wp = wp[wp.ldays.notna()].reset_index(drop=True)
N = len(wp); ii = np.arange(N); wa = wp.window_angle.astype(int).values; hj = wp.hj.values.astype(int); need = set(wp.gid)

def read_tab(folder, suffix, cols_ok):
    fs = sorted(glob.glob(os.path.join(folder, f'*_{suffix}.parquet')))
    if not fs: P(f'*_{suffix}.parquet が見つかりません:', folder); out.close(); sys.exit(1)
    parts = []
    for f in fs:
        t = pd.read_parquet(f); t = t[t.gid.isin(need)]
        parts.append(t[['gid'] + [c for c in t.columns if cols_ok(c)]])
    return pd.concat(parts, ignore_index=True).drop_duplicates('gid').set_index('gid').reindex(wp.gid.values)
def layer(T, fmt, j):
    return np.column_stack([T[fmt.format(k=k, j=j)].values.astype(np.float64) if fmt.format(k=k, j=j) in T else np.full(N, np.nan) for k in range(1, 9)])
def at_h(T, fmt, hk, fill=True):
    """(住戸, 8方位) の値。高さ hk（住戸ごと）。fill=True ならその高さに値がなければ下の高さの値（jload の日照と同じ）"""
    cur = np.full((N, 8), np.nan); res = np.full((N, 8), np.nan)
    for j in range(9):
        A = layer(T, fmt, j)
        cur = np.where(np.isnan(A), cur, A) if fill else A
        m = hk == j; res[m] = cur[m]
    return res
def pick(A8, dk, energy=False):
    v = A8[ii, dk - 1]; l = A8[ii, (dk - 2) % 8]; r = A8[ii, dk % 8]
    if energy:
        with np.errstate(all='ignore'): nb = 10 * np.log10(np.nanmean(np.column_stack([10 ** (l / 10), 10 ** (r / 10)]), axis=1))
    else: nb = np.nanmean(np.column_stack([l, r]), axis=1)
    return np.where(np.isfinite(v), v, nb)
H4 = np.ones(N, int)
# ---- 騒音 ----
TH = read_tab(PH, 'bldgH', lambda c: c.startswith(('L1_dir', 'max0_h', 'max1_h', 'mean1_h')))
def bcol(c):
    v = TH[f'{c}_h1'].values.astype(float) if f'{c}_h1' in TH else np.full(N, np.nan)
    return np.where(np.isfinite(v), v, TH[f'{c}_h0'].values.astype(float) if f'{c}_h0' in TH else np.nan)
NZ = {'A0': wp.L21.values.astype(float), 'B0': bcol('max0'), 'B1': bcol('max1'), 'B2': bcol('mean1'),
      'C': pick(at_h(TH, 'L1_dir{k}_h{j}', H4, fill=False), wa, energy=True), 'D': wp.LuH.values.astype(float)}
NZ['C'] = np.where(np.isfinite(NZ['C']), NZ['C'], np.nan)
del TH
# ---- 日照 ----
TS = read_tab(PS, 'sunJ', lambda c: c.startswith('sun_d'))
S4 = at_h(TS, 'sun_d{k}_h{j}', H4)
SN = {'B1': np.nanmax(np.where(np.isfinite(S4), S4, -1), axis=1), 'B2': np.nanmean(S4, axis=1), 'BS': pick(S4, np.full(N, 5)), 'C': pick(S4, wa), 'D': wp.sun.values.astype(float)}
SN['B1'] = np.where(SN['B1'] < 0, np.nan, SN['B1']); del TS, S4
# ---- 開け具合 ----
TO = read_tab(PO, 'openH', lambda c: c.startswith(('fd_d', 'opn_d')))
OPN = {'fdC': pick(at_h(TO, 'fd_d{k}_h{j}', H4), wa), 'opnC': pick(at_h(TO, 'opn_d{k}_h{j}', H4), wa),
       'fdD': pick(at_h(TO, 'fd_d{k}_h{j}', hj), wa), 'opnD': pick(at_h(TO, 'opn_d{k}_h{j}', hj), wa)}
del TO
ok = np.isfinite(NZ['D']) & np.isfinite(NZ['C']) & np.isfinite(SN['D']) & np.isfinite(SN['C']) & np.isfinite(OPN['fdD']) & np.isfinite(OPN['opnD']) & np.isfinite(OPN['fdC']) & np.isfinite(OPN['opnC'])
P('共通標本（30_core7 と同じ条件）の住戸×年', N, '／Cの値もそろう住戸×年', int(ok.sum()))
keep = np.where(ok)[0]; wp = wp.iloc[keep].reset_index(drop=True)
for Dct in (NZ, SN, OPN):
    for k in list(Dct): Dct[k] = Dct[k][keep]
N = len(wp); ii = np.arange(N); wa = wa[keep]; hj = hj[keep]
P(f'SAMPLE,{CITY},{N},{wp.bid.nunique()},{wp.muni.nunique()},{wp.mesh250.nunique()}')
P('値がない住戸×年（参考）：' + '、'.join(f'{k} {int(np.isnan(v).sum())}' for k, v in NZ.items()) + '／日照 ' + '、'.join(f'{k} {int(np.isnan(v).sum())}' for k, v in SN.items()))

# ===== 1. 分類の一致（基準＝D）=====
NB = [-np.inf, 50, 55, 60, 65, np.inf]; NL = ['50未満', '50〜55', '55〜60', '60〜65', '65以上']
SBN = [-np.inf, 0.001, 2, 4, np.inf]; SL = ['0時間', '0〜2', '2〜4', '4以上']
def cls(v, bins): return np.digitize(v, bins[1:-1])   # 0..len-2（NaN は呼ぶ前に除く）
def sums(x, r):
    d = x - r; return f'{d.sum():.4f},{np.abs(d).sum():.4f},{(d ** 2).sum():.4f},{x.sum():.4f},{r.sum():.4f},{(x ** 2).sum():.4f},{(r ** 2).sum():.4f},{(x * r).sum():.4f}'
P('\n===== 1. 騒音の分類：基準＝窓の方位の外壁・所在階（D）=====')
P('NSUM,都市,値,N,基準65以上,値65以上,両方65以上,見逃し(基準65以上で値65未満),過大(値65以上で基準65未満),うち基準55未満,うち基準50未満,5区分が一致,差の和,絶対差の和,差の2乗和,値の和,基準の和,値の2乗和,基準の2乗和,積の和')
r_all = NZ['D']
for nm in ['A0', 'B0', 'B1', 'B2', 'C']:
    x = NZ[nm]; m = np.isfinite(x); xv, rv = x[m], r_all[m]
    r65, x65 = rv >= 65, xv >= 65
    tp, fn, fp = int((r65 & x65).sum()), int((r65 & ~x65).sum()), int((~r65 & x65).sum())
    fp55, fp50 = int((x65 & (rv < 55)).sum()), int((x65 & (rv < 50)).sum())
    cx, cr = cls(xv, NB), cls(rv, NB)
    P(f'NSUM,{CITY},{nm},{m.sum()},{int(r65.sum())},{int(x65.sum())},{tp},{fn},{fp},{fp55},{fp50},{int((cx == cr).sum())},{sums(xv, rv)}')
    ct = pd.crosstab(cr, cx)
    for a in ct.index:
        for b in ct.columns:
            if ct.at[a, b]: P(f'NCLS,{CITY},{nm},{NL[a]},{NL[b]},{int(ct.at[a, b])}')
    sens = tp / max(tp + fn, 1) * 100; ppv = tp / max(tp + fp, 1) * 100
    P(f'  {nm}: 基準で65 dB以上の住戸×年 {int(r65.sum())} のうち、この値でも65以上 {sens:.1f}%（見逃し {fn}）／この値で65以上 {int(x65.sum())} のうち基準でも65以上 {ppv:.1f}%、基準55未満 {fp55}（{fp55 / max(int(x65.sum()), 1) * 100:.1f}%）'
      f'／5区分の一致 {np.mean(cx == cr) * 100:.1f}%／平均の差 {np.mean(xv - rv):+.2f} dB、平均絶対差 {np.mean(np.abs(xv - rv)):.2f} dB、相関 {np.corrcoef(xv, rv)[0, 1]:.3f}')
P('\n===== 2. 日照の分類：基準＝窓の方位の外壁・所在階（D）=====')
P('SSUM,都市,標本,値,N,基準0時間,うち値4時間以上,うち値0時間,基準4時間以上,うち値0時間,うち値4時間以上,4区分が一致,差の和,絶対差の和,差の2乗和,値の和,基準の和,値の2乗和,基準の2乗和,積の和')
south = np.isin(wa, [4, 5, 6])
for sub, sm in [('全住戸', np.ones(N, bool)), ('南東〜南西向き', south)]:
    for nm in ['B1', 'B2', 'BS', 'C']:
        x = SN[nm]; m = sm & np.isfinite(x); xv, rv = x[m], SN['D'][m]
        r0, r4 = rv < 0.001, rv >= 4
        cx, cr = cls(xv, SBN), cls(rv, SBN)
        P(f'SSUM,{CITY},{sub},{nm},{m.sum()},{int(r0.sum())},{int((r0 & (xv >= 4)).sum())},{int((r0 & (xv < 0.001)).sum())},{int(r4.sum())},{int((r4 & (xv < 0.001)).sum())},{int((r4 & (xv >= 4)).sum())},{int((cx == cr).sum())},{sums(xv, rv)}')
        ct = pd.crosstab(cr, cx)
        for a in ct.index:
            for b in ct.columns:
                if ct.at[a, b]: P(f'SCLS,{CITY},{sub},{nm},{SL[a]},{SL[b]},{int(ct.at[a, b])}')
        P(f'  {sub} {nm}: 基準で日照0時間 {int(r0.sum())} のうち、この値で4時間以上 {np.mean(xv[r0] >= 4) * 100 if r0.any() else np.nan:.1f}%、0時間 {np.mean(xv[r0] < 0.001) * 100 if r0.any() else np.nan:.1f}%'
          f'／4区分の一致 {np.mean(cx == cr) * 100:.1f}%／平均絶対差 {np.mean(np.abs(xv - rv)):.2f} 時間、相関 {np.corrcoef(xv, rv)[0, 1]:.3f}')

# ===== 3. 方位と高さの寄与（階の帯ごと）=====
P('\n===== 3. 方位の寄与（C−建物の値）と高さの寄与（D−C）、所在階の帯ごと =====')
band = np.select([hj == 0, hj == 1, hj <= 4, hj <= 6], ['1階', '2階', '3〜5階', '6〜10階'], '11階以上')
P('NBAND,都市,帯,N,方位の寄与の和(C−B1),その絶対値の和,高さの寄与の和(D−C),その絶対値の和,|D−C|≥3 dB,5区分がCとDで異なる,Cで65未満→Dで65以上,Cで65以上→Dで65未満,建物の最大(B1)で65以上→Dで55未満')
P('SBAND,都市,帯,標本,N,方位の寄与の和(C−B1),その絶対値の和,高さの寄与の和(D−C),その絶対値の和,|D−C|≥1時間,4区分がCとDで異なる,Cで0時間→Dで1時間以上,Cで1時間以上→Dで0時間,Cで4時間以上→Dで0時間')
for b in ['1階', '2階', '3〜5階', '6〜10階', '11階以上']:
    m = (band == b) & np.isfinite(NZ['B1'])
    if m.sum():
        C_, D_, B_ = NZ['C'][m], NZ['D'][m], NZ['B1'][m]; do, dh = C_ - B_, D_ - C_
        P(f'NBAND,{CITY},{b},{m.sum()},{do.sum():.3f},{np.abs(do).sum():.3f},{dh.sum():.3f},{np.abs(dh).sum():.3f},{int((np.abs(dh) >= 3).sum())},{int((cls(C_, NB) != cls(D_, NB)).sum())},{int(((C_ < 65) & (D_ >= 65)).sum())},{int(((C_ >= 65) & (D_ < 65)).sum())},{int(((B_ >= 65) & (D_ < 55)).sum())}')
        P(f'  騒音 {b}: N {m.sum()}／方位の寄与 平均 {do.mean():+.2f} dB（絶対値 {np.abs(do).mean():.2f}）／高さの寄与 平均 {dh.mean():+.2f} dB（絶対値 {np.abs(dh).mean():.2f}、3 dB以上 {np.mean(np.abs(dh) >= 3) * 100:.1f}%）／5区分がCとDで異なる {np.mean(cls(C_, NB) != cls(D_, NB)) * 100:.1f}%')
    for sub, sm in [('全住戸', np.ones(N, bool)), ('南東〜南西向き', south)]:
        m = (band == b) & sm & np.isfinite(SN['B1'])
        if not m.sum(): continue
        C_, D_, B_ = SN['C'][m], SN['D'][m], SN['B1'][m]; do, dh = C_ - B_, D_ - C_
        P(f'SBAND,{CITY},{b},{sub},{m.sum()},{do.sum():.3f},{np.abs(do).sum():.3f},{dh.sum():.3f},{np.abs(dh).sum():.3f},{int((np.abs(dh) >= 1).sum())},{int((cls(C_, SBN) != cls(D_, SBN)).sum())},{int(((C_ < 0.001) & (D_ >= 1)).sum())},{int(((C_ >= 1) & (D_ < 0.001)).sum())},{int(((C_ >= 4) & (D_ < 0.001)).sum())}')
        P(f'  日照 {b} {sub}: N {m.sum()}／方位の寄与 平均 {do.mean():+.2f} 時間／高さの寄与 平均 {dh.mean():+.2f} 時間（絶対値 {np.abs(dh).mean():.2f}、1時間以上 {np.mean(np.abs(dh) >= 1) * 100:.1f}%）／4区分がCとDで異なる {np.mean(cls(C_, SBN) != cls(D_, SBN)) * 100:.1f}%')

# ===== 4. 建物単位の値では捉えられない、建物内のばらつき =====
P('\n===== 4. 建物内のばらつき（建物単位の値は建物内で一定）=====')
bid = wp.bid.values
def within(v):
    s = pd.Series(v); g = s.groupby(bid); return v - g.transform('mean').values, g.transform('size').values
for lab, v in [('騒音D', NZ['D']), ('騒音C', NZ['C']), ('騒音D−C', NZ['D'] - NZ['C']), ('日照D', SN['D']), ('日照C', SN['C']), ('日照D−C', SN['D'] - SN['C'])]:
    w, n = within(v); m2 = n >= 2
    P(f'VAR,{CITY},{lab},{int(m2.sum())},{np.var(v[m2]):.5f},{np.mean(w[m2] ** 2):.5f}')
    P(f'  {lab}: 2戸以上の建物の住戸×年 {int(m2.sum())}／全体の分散 {np.var(v[m2]):.3f}、建物内の分散 {np.mean(w[m2] ** 2):.3f}（{np.mean(w[m2] ** 2) / max(np.var(v[m2]), 1e-12) * 100:.1f}%）')
g = pd.DataFrame({'bid': bid, 'D': NZ['D'], 'B1': NZ['B1'], 'sD': SN['D'], 'south': south}).groupby('bid')
a = g.agg(n=('D', 'size'), hi=('D', 'max'), lo=('D', 'min'), b1=('B1', 'first'))
a = a[a.n >= 2]
ncl = pd.Series(cls(NZ['D'], NB)).groupby(bid).nunique().reindex(a.index)
P(f'HET,{CITY},騒音：2戸以上の建物,{len(a)}')
P(f'HET,{CITY},騒音：65以上と55未満の住戸が同じ建物に,{int(((a.hi >= 65) & (a.lo < 55)).sum())}')
P(f'HET,{CITY},騒音：65以上と60未満の住戸が同じ建物に,{int(((a.hi >= 65) & (a.lo < 60)).sum())}')
P(f'HET,{CITY},騒音：65以上の住戸がある建物,{int((a.hi >= 65).sum())}')
P(f'HET,{CITY},騒音：5区分で2区分以上に分かれる建物,{int((ncl >= 2).sum())}')
P(f'HET,{CITY},騒音：建物の最大(B1)が65以上の建物,{int((a.b1 >= 65).sum())}')
P(f'HET,{CITY},騒音：そのうちDが65以上の住戸がない建物,{int(((a.b1 >= 65) & (a.hi < 65)).sum())}')
s = pd.DataFrame({'bid': bid, 'sD': SN['D']})[south].groupby('bid').sD.agg(['size', 'min', 'max']); s = s[s['size'] >= 2]
P(f'HET,{CITY},日照：南東〜南西向きが2戸以上の建物,{len(s)}')
P(f'HET,{CITY},日照：南東〜南西向きで0時間と4時間以上の住戸が同じ建物に,{int(((s["min"] < 0.001) & (s["max"] >= 4)).sum())}')
P(f'HET,{CITY},日照：南東〜南西向きで1時間以上の差がある建物,{int(((s["max"] - s["min"]) >= 1).sum())}')
P(f'  騒音：2戸以上の建物 {len(a)} 棟のうち、65 dB以上と55 dB未満の住戸が同じ建物にある {int(((a.hi >= 65) & (a.lo < 55)).sum())} 棟、5区分で2区分以上に分かれる {int((ncl >= 2).sum())} 棟／建物の最大（4 m）が65以上の {int((a.b1 >= 65).sum())} 棟のうち、所在階の窓側では65以上の住戸がない {int(((a.b1 >= 65) & (a.hi < 65)).sum())} 棟')

# ===== 5. 回帰：同じ標本で 4 m の値（C）と所在階の値（D）を入れ替える =====
P('\n===== 5. 回帰：同じ標本・同じ建物の中で、Cの値（窓の方位・4 m）とDの値（窓の方位・所在階）を入れ替える =====')
WA = [c for c in CB if c.startswith('wa_')]; BASE = [c for c in CB if not c.startswith('wa_')]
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
def run(tag, y, X, keys, fe='bid', extra=None):
    r = feols2(wp, y, X + (BASE if extra is None else extra), fe=fe)
    if r is None: P(f'--- {tag} | 標本が少なすぎます'); return
    r, n, ng = r; P(f'--- {tag} | N={n} 群={ng}')
    for k in keys:
        if k in r.index:
            P(f'  {k:9s} {100*r.b[k]:8.3f}%  (SE 250 m {100*r.s250[k]:.3f} ／ 区 {100*r.smuni[k]:.3f})')
            P(f'RESULT,{CITY},{tag.split()[0]},{k},{100*r.b[k]:.4f},{100*r.s250[k]:.4f},{100*r.smuni[k]:.4f},{n},{ng}')
grp = np.where(south, 'S', np.where(np.isin(wa, [3, 7]), 'EW', 'N'))
for L, nz, sn, fd, op in [('D', NZ['D'], SN['D'], OPN['fdD'], OPN['opnD']), ('C', NZ['C'], SN['C'], OPN['fdC'], OPN['opnC'])]:
    wp[f'sun{L}'] = sn; wp[f'L10{L}'] = (np.clip(nz, 40, None) - 40) / 10; wp[f'opn10{L}'] = op * 10
    for lo, hi, nm in [(50, 55, 'H50_55'), (55, 60, 'H55_60'), (60, 65, 'H60_65'), (65, 999, 'H65p')]: wp[f'{nm}{L}'] = ((nz >= lo) & (nz < hi)).astype(float)
    for lo, hi, nm in [(10, 30, 'F10_30'), (30, 100, 'F30_100'), (100, 299.5, 'F100_300'), (299.5, 1e9, 'F300')]: wp[f'{nm}{L}'] = ((fd >= lo) & (fd < hi)).astype(float)
    for nm, m in [('EW', grp == 'EW'), ('S_0', (grp == 'S') & (sn < 0.001)), ('S_0_2', (grp == 'S') & (sn >= 0.001) & (sn < 2)), ('S_2_4', (grp == 'S') & (sn >= 2) & (sn < 4)), ('S_4p', (grp == 'S') & (sn >= 4))]: wp[f'{nm}{L}'] = m.astype(float)
def V(L, names): return [f'{n}{L}' for n in names]
HB = ['H50_55', 'H55_60', 'H60_65', 'H65p']; OB = ['F10_30', 'F30_100', 'F100_300', 'F300', 'opn10']; KB = ['EW', 'S_0', 'S_0_2', 'S_2_4', 'S_4p']
for L, lab in [('D', '所在階（本文の値）'), ('C', '4 m')]:
    P(f'\n== 外壁の値：窓の方位・{lab} ==')
    X = WA + V(L, ['sun'] + HB + OB); run(f'R4{L} 募集家賃：窓の向き＋日照＋騒音の区分＋開け具合', 'y', X, WA + V(L, ['sun'] + HB + ['opn10']))
    X = WA + V(L, ['sun'] + HB); run(f'R3{L} 募集家賃：開け具合なし', 'y', X, V(L, ['sun'] + HB))
    X = WA + V(L, ['sun', 'L10'] + OB); run(f'R6{L} 募集家賃：騒音10 dBあたり', 'y', X, V(L, ['sun', 'L10']))
    X = V(L, KB + HB + OB); run(f'K2{L} 募集家賃：南寄りを日照で分けた群', 'y', X, V(L, KB + ['H65p']), extra=CBK)
    X = WA + V(L, ['sun'] + HB + OB) + ['y']; run(f'D2{L} 掲載期間：募集家賃を調整', 'ldays', X, V(L, ['sun'] + HB))
    X = WA + V(L, ['sun', 'L10'] + OB) + ['y']; run(f'D3{L} 掲載期間：騒音10 dBあたり', 'ldays', X, V(L, ['sun', 'L10']))
# 参考：建物の固定効果を使えない建物単位の値は、近隣（約250 m四方）の固定効果で比べる（建物の違いが混ざる）
P('\n== 参考：近隣（約250 m四方）の固定効果。建物単位の値（A0・B1）と外壁の値（C・D）を同じ式で比べる。建物の属性を調整するが、建物の違いが混ざる ==')
BC = [c for c in ['age', 'age2', 'floors', 'lwalk', 'bus', 'apt', 'new'] if c in wp] + [c for c in wp.columns if c.startswith('kz_')]
for nm in ['A0', 'B1', 'C', 'D']:
    x = NZ[nm]
    for lo, hi, hn in [(50, 55, 'H50_55'), (55, 60, 'H55_60'), (60, 65, 'H60_65'), (65, 999, 'H65p')]: wp[f'{hn}n{nm}'] = np.where(np.isfinite(x), ((x >= lo) & (x < hi)).astype(float), np.nan)
    wp[f'L10n{nm}'] = (np.clip(x, 40, None) - 40) / 10
    run(f'N{nm} 近隣FE 募集家賃：騒音の区分（{nm}）', 'y', WA + [f'{h}n{nm}' for h in HB], [f'{h}n{nm}' for h in HB], fe='mesh250', extra=BASE + BC)
    run(f'NL{nm} 近隣FE 募集家賃：騒音10 dBあたり（{nm}）', 'y', WA + [f'L10n{nm}'], [f'L10n{nm}'], fe='mesh250', extra=BASE + BC)
for nm in ['B2', 'C', 'D']:
    wp[f'sunn{nm}'] = SN[nm]
    run(f'NS{nm} 近隣FE 募集家賃：冬至の日照（{nm}）', 'y', WA + [f'sunn{nm}'], [f'sunn{nm}'], fe='mesh250', extra=BASE + BC)
P('\n完了。この res_J.txt を返送してください。'); out.close()
