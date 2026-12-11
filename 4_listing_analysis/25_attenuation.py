# -*- coding: utf-8 -*-
# Estimates restricted to apartments with a reliable match to the façade (attenuation from estimation error).
"""本研究 第13版：推計誤差による係数の希釈（0への引き寄せ）の確認。
使い方: python src/25_attenuation.py work_tokyo sunJ plateauH facadeqc
        python src/25_attenuation.py work_osaka sunJ plateauH facadeqc
  （20_joint.py と同じ3つのフォルダに、キットに入っている facadeqc フォルダを加えます。jload.py を src に置いてください）
出力: 作業フォルダの atten_J.txt（これを返送してください）。集計表だけで、個々の物件の情報は含みません。

内容
 A. 対応づけの確かさで標本を絞り、表2の主な式（M4：窓の向き＋日照＋騒音の区分、M5：騒音10 dBあたり）を推定し直す。
    窓の向きと外壁面・階の対応づけの誤りで係数が0に引き寄せられているなら、確かな住戸に絞るほど係数は大きくなるはず。
    Q1 窓の向きの外壁面そのものの値がある（両隣の方位で補っていない）、日照・騒音とも
    Q2 所在階の高さに外壁面の値がある（下の高さの値で補っていない）、日照・騒音とも
    Q3 建物の階数が合う（PLATEAUの建物の高さ÷募集の建物の階数が2.5〜4.0 m）
    Q4 窓の向きの外壁面の辺が、その方位の中心から平均10度以内（方位の取り違えが起きにくい）
    Q5 建物の形が単純（建物面積÷最小外接長方形の面積が0.9以上、外壁のある方位が4以下）
    Q6 Q1〜Q5のすべて、Q7 Q1〜Q3＋方位のずれ5度以内
 B. 古典的な測定誤差を仮定したとき、既往研究の大きさ（騒音1 dBあたり−0.5%、日照1時間あたり+2.6%）に係数を戻すのに必要な誤差の大きさ。"""
import sys, os, glob, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jload import load, feols
W, PS, PH, PQ = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
out = open(f'{W}/atten_J.txt', 'w', encoding='utf-8')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); out.write(s + '\n'); out.flush()
P('=== 本研究 推計誤差による希釈の確認（atten_J）===')
wp, CB, CBK, KN, HN = load(W, PS, PH, P)
if not HN: P('騒音の表がないため実行できません（3つ目に plateauH のフォルダを指定してください）'); out.close(); sys.exit(1)
wp = wp[wp.ldays.notna()].reset_index(drop=True)   # 表2と同じ共通標本
wp['L10'] = (wp.LuH.clip(lower=40) - 40) / 10
WA = [c for c in CB if c.startswith('wa_')]; BASE = [c for c in CB if not c.startswith('wa_')]
P('共通標本の住戸×年', len(wp), '／建物', wp.bid.nunique())

# ---- 対応づけの確かさの印 ----
ii = np.arange(len(wp)); wa = wp.window_angle.astype(int).values; hj = wp.hj.values.astype(int); need = set(wp.gid)
def tab(folder, pat, cols):
    fs = sorted(glob.glob(os.path.join(folder, pat)))
    if not fs: P('見つかりません:', folder, pat); out.close(); sys.exit(1)
    import pyarrow.parquet as pq
    def rd(f):
        have = set(pq.read_schema(f).names); return pd.read_parquet(f, columns=['gid'] + [c for c in cols if c in have])
    return pd.concat([t[t.gid.isin(need)] for t in (rd(f) for f in fs)], ignore_index=True).drop_duplicates('gid').set_index('gid').reindex(wp.gid.values)
SC = [f'sun_d{k}_h{j}' for k in range(1, 9) for j in range(9)]
T = tab(PS, '*_sunJ.parquet', [c for c in SC] + ['height'])
TH = tab(PH, '*_bldgH.parquet', [f'L1_dir{k}_h{j}' for k in range(1, 9) for j in range(9)])
Q = tab(PQ, '*_facadeqc.parquet', ['rect', 'nsec'] + [f'off_d{k}' for k in range(1, 9)])
def pick(df, fmt):
    A = np.full((len(wp), 8, 9), np.nan)
    for k in range(1, 9):
        for j in range(9):
            c = fmt.format(k=k, j=j)
            if c in df: A[:, k - 1, j] = df[c].values
    return A
AS = pick(T, 'sun_d{k}_h{j}'); AH = pick(TH, 'L1_dir{k}_h{j}')
own_dir =np.isfinite(AS[ii, wa - 1, :]).any(1) & np.isfinite(AH[ii, wa - 1, :]).any(1)
own_lvl = np.isfinite(AS[ii, wa - 1, hj]) & np.isfinite(AH[ii, wa - 1, hj])
ratio = T.height.values / wp.house_kaisuu.clip(lower=1).values
h_ok = (ratio >= 2.5) & (ratio <= 4.0)
off = np.column_stack([Q[f'off_d{k}'].values for k in range(1, 9)])[ii, wa - 1]
rect = Q.rect.values; nsec = Q.nsec.values
FL = {'Q1': own_dir, 'Q2': own_lvl, 'Q3': h_ok, 'Q4': np.nan_to_num(off, nan=99) <= 10, 'Q5': (np.nan_to_num(rect) >= 0.9) & (np.nan_to_num(nsec, nan=9) <= 4)}
FL['Q6'] = FL['Q1'] & FL['Q2'] & FL['Q3'] & FL['Q4'] & FL['Q5']
FL['Q7'] = FL['Q1'] & FL['Q2'] & FL['Q3'] & (np.nan_to_num(off, nan=99) <= 5)
LAB = {'全': '全標本（表2と同じ）', 'Q1': '窓の向きの外壁面そのものの値（日照・騒音）', 'Q2': '所在階の高さの値（日照・騒音）', 'Q3': '建物の階数が合う（2.5〜4.0 m/階）',
       'Q4': '方位のずれ10度以内', 'Q5': '単純な形（長方形度0.9以上・4方位以下）', 'Q6': 'Q1〜Q5すべて', 'Q7': 'Q1〜Q3＋方位のずれ5度以内'}
P('\n===== 記述：各条件を満たす住戸×年の割合 =====')
P(f'  方位のずれ（窓の向きの外壁面、度）: 中央値 {np.nanmedian(off):.1f}、四分位 {np.nanpercentile(off, 25):.1f}〜{np.nanpercentile(off, 75):.1f}、欠測 {100*np.isnan(off).mean():.1f}%')
P(f'  高さ÷階数（m）: 中央値 {np.nanmedian(ratio):.2f}、四分位 {np.nanpercentile(ratio, 25):.2f}〜{np.nanpercentile(ratio, 75):.2f}')
for k, m in FL.items(): P(f'  {k} {LAB[k]}: {100*m.mean():.1f}%（{int(m.sum())}）')
sv = wp.sun.values; Lv = wp.LuH.values; sth = wp.window_angle.isin([4, 5, 6]).values
P('  南東〜南西向きの冬至の日照の平均（全／Q6）: '
  f'{np.nanmean(sv[sth]):.2f}／{np.nanmean(sv[sth & FL["Q6"]]):.2f} 時間 ; 騒音65 dB以上の割合 {100*np.mean(Lv >= 65):.2f}%／{100*np.mean(Lv[FL["Q6"]] >= 65):.2f}%')

def run(tag, df, y, X, keys, cl='muni'):
    r, n, ng, nc = feols(df, y, X, 'bid', cl=cl)
    P(f'--- {tag} | N={n} 建物={ng} クラスタ（{cl}）={nc}')
    for k in keys:
        if k in r.index:
            P(f'  {k:8s} {100*r.b[k]:8.3f}%  (SE {100*r.se[k]:.3f})')
            P(f'RESULT,{tag.split()[0]},{cl},{k},{100*r.b[k]:.4f},{100*r.se[k]:.4f},{n},{ng}')
    return r
P('\n===== A. 対応づけの確かさで絞った推定（同じ建物の中、市区町村クラスタ）=====')
P('  家賃 M4＝窓の向き＋日照＋騒音の区分（表2の「同時」）、家賃 M5＝窓の向き＋日照＋騒音10 dBあたり、掲載期間 M4＝M4＋募集家賃')
for k in ['全', 'Q1', 'Q2', 'Q3', 'Q4', 'Q5', 'Q6', 'Q7']:
    q = wp if k == '全' else wp[FL[k]]
    P(f'\n== {k} {LAB[k]} ==')
    run(f'{k}-家賃M4', q, 'y', WA + ['sun'] + HN + BASE, ['sun', 'H60_65', 'H65p', 'wa_5'])
    run(f'{k}-家賃M5', q, 'y', WA + ['sun', 'L10'] + BASE, ['L10'])
    run(f'{k}-掲載M4', q, 'ldays', WA + ['sun'] + HN + ['y'] + BASE, ['sun', 'H60_65', 'H65p'])
    if k in ('全', 'Q6'): run(f'{k}-家賃M4 250m', q, 'y', WA + ['sun'] + HN + BASE, ['sun', 'H65p'], cl='mesh250')

# ---- B. 古典的な測定誤差の目安 ----
def resid_sd(df, v, X, fe='bid'):
    z = df[list(dict.fromkeys([v, fe] + X))].dropna(); z = z[z.groupby(fe)[v].transform('size') >= 2]
    g = pd.factorize(z[fe])[0]; ng = g.max() + 1; cnt = np.bincount(g, minlength=ng)
    def dm(a): return a - (np.bincount(g, weights=a, minlength=ng) / cnt)[g]
    Y = dm(z[v].values.astype(float)); XX = np.empty((len(z), len(X)), dtype=np.float32)
    for j, c in enumerate(X): XX[:, j] = dm(z[c].values.astype(float))
    XX = XX[:, XX.std(0) > 1e-7]; CH = 400000; k = XX.shape[1]; XtX = np.zeros((k, k)); Xty = np.zeros(k)
    for i in range(0, len(z), CH): x = XX[i:i + CH].astype(np.float64); XtX += x.T @ x; Xty += x.T @ Y[i:i + CH]
    b = np.linalg.pinv(XtX) @ Xty; e = np.concatenate([Y[i:i + CH] - XX[i:i + CH].astype(np.float64) @ b for i in range(0, len(z), CH)])
    return float(np.std(Y)), float(np.std(e))
P('\n===== B. 古典的な測定誤差を仮定した目安（全標本）=====')
P('  観測値＝真の値＋誤差（誤差は真の値・他の説明変数と無相関）なら、係数は「信頼度」λ倍に縮む。既往研究の大きさに戻すのに必要なλと誤差の標準偏差を示す。')
P('  sd_within＝建物平均からのずれの標準偏差、sd_resid＝さらに窓の向き・階・面積などを除いた残りの標準偏差（係数の識別に使われる変動）')
rS = feols(wp, 'y', WA + ['sun', 'L10'] + BASE, 'bid')[0]
for v, others, bench, unit, scale in [('sun', ['L10'], 2.6, '時間', 1.0), ('L10', ['sun'], -0.5, 'dB', 10.0)]:
    sw, sr = resid_sd(wp, v, WA + others + BASE)
    bo = 100 * rS.b[v] / scale; lam = bo / bench
    u = sr * scale * np.sqrt(max(0.0, 1 - lam)); t = sr * scale * np.sqrt(max(lam, 0.0))
    P(f'  {v}: 係数 {bo:.4f}%/{unit}、既往研究 {bench}%/{unit} → 必要な信頼度 λ={lam:.3f}' + ('（λが0以下＝符号が逆で、古典的な誤差では説明できない）' if lam <= 0 else ''))
    P(f'     sd_within {sw*scale:.3f} {unit}、sd_resid {sr*scale:.3f} {unit} → 必要な誤差の標準偏差 {u:.3f} {unit}、そのとき真の値の変動は {t:.3f} {unit}')
    P(f'RESULT,B,{v},{bo:.5f},{bench},{lam:.4f},{sw*scale:.4f},{sr*scale:.4f},{u:.4f},{t:.4f}')
P('\n完了。この atten_J.txt を返送してください。'); out.close()
