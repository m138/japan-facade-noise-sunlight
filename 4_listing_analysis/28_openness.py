# -*- coding: utf-8 -*-
# Models with openness in front of the window (distance to the nearest building in front and visible sky fraction).
"""本研究 第15版：窓の前の開け具合（眺望・明るさ）による交絡の確認。
使い方: python src/28_openness.py work_tokyo sunJ plateauH openH
        python src/28_openness.py work_osaka sunJ plateauH openH
  （25_attenuation.py の facadeqc の代わりに、キットに入っている openH フォルダを指定します。jload.py を src に置いてください）
出力: 作業フォルダの open_J.txt（これを返送してください）。集計表だけで、個々の物件の情報は含みません。

開け具合の表（openH/*_openH.parquet、PLATEAUだけから計算、外壁面の向き k×高さ j ごと）
  fd  ＝窓の正面方向で、その高さより高い建物に当たるまでの距離（m、300 mで打ち切り）
  opn ＝空の見える割合の目安（正面±80度の9方向で 1−sin(周囲の建物の仰角) を正面に近いほど重く平均、0〜1、何も遮らなければ1）
幹線道路に面した窓は、騒音が大きいと同時に前が開けていることが多い。開け具合が家賃に正に効くなら、騒音の係数は0に引き寄せられる。
 O1 開け具合を加えて表2の式（家賃 M4・M5、掲載期間 M4）を推定し直す（騒音・日照の係数が変わるか）
 O2 開け具合をそろえて比べる：前が30 m以上開けた住戸だけ（開けた空間が道路かそれ以外か＝騒音の高低で比べる）、前が10 m未満の住戸だけ"""
import sys, os, glob, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jload import load, feols
W, PS, PH, PO = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
out = open(f'{W}/open_J.txt', 'w', encoding='utf-8')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); out.write(s + '\n'); out.flush()
P('=== 本研究 窓の前の開け具合による交絡の確認（open_J）===')
wp, CB, CBK, KN, HN = load(W, PS, PH, P)
if not HN: P('騒音の表がないため実行できません（3つ目に plateauH のフォルダを指定してください）'); out.close(); sys.exit(1)
wp = wp[wp.ldays.notna()].reset_index(drop=True)   # 表2と同じ共通標本
wp['L10'] = (wp.LuH.clip(lower=40) - 40) / 10
WA = [c for c in CB if c.startswith('wa_')]; BASE = [c for c in CB if not c.startswith('wa_')]
P('共通標本の住戸×年', len(wp), '／建物', wp.bid.nunique())
fs = sorted(glob.glob(os.path.join(PO, '*_openH.parquet')))
if not fs: P('*_openH.parquet が見つかりません:', PO); out.close(); sys.exit(1)
need = set(wp.gid); T = pd.concat([t[t.gid.isin(need)] for t in (pd.read_parquet(f) for f in fs)], ignore_index=True).drop_duplicates('gid').set_index('gid').reindex(wp.gid.values)
ii = np.arange(len(wp)); wa = wp.window_angle.astype(int).values; hj = wp.hj.values.astype(int)
def unit(key):
    """jload の日照と同じ取り方：窓の向き・階の高さ、なければ下の高さ、なければ両隣の方位の平均"""
    A = np.full((len(wp), 8, 9), np.nan, dtype=np.float32)
    for k in range(1, 9):
        for j in range(9):
            c = f'{key}_d{k}_h{j}'
            if c in T: A[:, k - 1, j] = T[c].values
    for j in range(1, 9): A[:, :, j] = np.where(np.isnan(A[:, :, j]), A[:, :, j - 1], A[:, :, j])
    v = A[ii, wa - 1, hj]; nb = np.nanmean(np.column_stack([A[ii, (wa - 2) % 8, hj], A[ii, wa % 8, hj]]), axis=1)
    return np.where(np.isfinite(v), v, nb)
import warnings; warnings.filterwarnings('ignore')
wp['fd'] = unit('fd'); wp['opn'] = unit('opn')
n0 = len(wp); wp = wp[wp.fd.notna() & wp.opn.notna()].reset_index(drop=True); P('開け具合の値がある住戸×年', len(wp), f'（{100*len(wp)/n0:.1f}%）')
wp['lfd'] = np.log(wp.fd.clip(1, 300)); wp['opn10'] = wp.opn * 10   # 開け具合0.1あたり
for lo, hi, nm in [(0, 10, 'F0_10'), (10, 30, 'F10_30'), (30, 100, 'F30_100'), (100, 299.5, 'F100_300'), (299.5, 1e9, 'F300')]: wp[nm] = ((wp.fd >= lo) & (wp.fd < hi)).astype(float)
FB = ['F10_30', 'F30_100', 'F100_300', 'F300']   # 基準は前の建物まで10 m未満

P('\n===== 記述 =====')
P('  前の建物までの距離（m）の分位 10・25・50・75・90%:', np.round(wp.fd.quantile([.1, .25, .5, .75, .9]).values, 1).tolist())
P('  空の見える割合の分位 10・25・50・75・90%:', np.round(wp.opn.quantile([.1, .25, .5, .75, .9]).values, 3).tolist())
nb = pd.cut(wp.LuH, [-1, 50, 55, 60, 65, 200], labels=['50 dB未満', '50〜55', '55〜60', '60〜65', '65 dB以上'], right=False)
P('  騒音区分ごとの平均：前の建物までの距離（中央値）／空の見える割合／日照（時間）')
for k in nb.cat.categories:
    q = wp[nb == k]; P(f'    {k:9s} {q.fd.median():6.1f} m ／ {q.opn.mean():.3f} ／ {q.sun.mean():.2f} 時間（{len(q)}）')
def wdm(v):
    g = wp.groupby('bid')[v].transform('mean'); return wp[v] - g
for a, b in [('LuH', 'opn'), ('LuH', 'lfd'), ('sun', 'opn'), ('sun', 'lfd'), ('LuH', 'sun')]:
    P(f'  同じ建物の中の相関（建物平均からのずれ） {a}×{b}: {np.corrcoef(wdm(a).fillna(0), wdm(b).fillna(0))[0, 1]:.3f}')

def run(tag, df, y, X, keys, cl='muni'):
    r, n, ng, nc = feols(df, y, X, 'bid', cl=cl)
    P(f'--- {tag} | N={n} 建物={ng} クラスタ（{cl}）={nc}')
    for k in keys:
        if k in r.index:
            P(f'  {k:9s} {100*r.b[k]:8.3f}%  (SE {100*r.se[k]:.3f})'); P(f'RESULT,{tag.split()[0]},{cl},{k},{100*r.b[k]:.4f},{100*r.se[k]:.4f},{n},{ng}')
EX = ['sun'] + HN
P('\n===== O1. 開け具合を加える（同じ建物の中、市区町村クラスタ）=====')
P('  家賃 M4＝窓の向き＋日照＋騒音の区分（表2の「同時」）。opn10＝空の見える割合0.1あたり、lfd＝前の建物までの距離（対数）、F…＝距離の区分（10 m未満が基準）')
run('O1a 家賃M4（表2と同じ）', wp, 'y', WA + EX + BASE, ['wa_5'] + EX)
run('O1b 家賃M4＋空の見える割合', wp, 'y', WA + EX + ['opn10'] + BASE, ['wa_5'] + EX + ['opn10'])
run('O1c 家賃M4＋前の建物までの距離（対数）', wp, 'y', WA + EX + ['lfd'] + BASE, ['wa_5'] + EX + ['lfd'])
run('O1d 家賃M4＋距離の区分＋空の見える割合', wp, 'y', WA + EX + FB + ['opn10'] + BASE, ['wa_5'] + EX + FB + ['opn10'])
run('O1d 家賃M4＋距離の区分＋空の見える割合（250 m）', wp, 'y', WA + EX + FB + ['opn10'] + BASE, ['wa_5'] + EX + FB + ['opn10'], 'mesh250')
run('O1e 家賃M5（10 dBあたり）', wp, 'y', WA + ['sun', 'L10'] + BASE, ['sun', 'L10'])
run('O1f 家賃M5＋距離の区分＋空の見える割合', wp, 'y', WA + ['sun', 'L10'] + FB + ['opn10'] + BASE, ['sun', 'L10'] + FB + ['opn10'])
run('O1g 掲載期間M4（表2と同じ）', wp, 'ldays', WA + EX + ['y'] + BASE, EX)
run('O1h 掲載期間M4＋距離の区分＋空の見える割合', wp, 'ldays', WA + EX + FB + ['opn10', 'y'] + BASE, EX + FB + ['opn10'])
P('\n===== O2. 開け具合をそろえて比べる（家賃 M4）=====')
q = wp[wp.fd >= 30]; run('O2a 前が30 m以上開けた住戸だけ', q, 'y', WA + EX + ['opn10'] + BASE, ['wa_5'] + EX + ['opn10'])
q = wp[wp.fd >= 100]; run('O2b 前が100 m以上開けた住戸だけ', q, 'y', WA + EX + ['opn10'] + BASE, ['wa_5'] + EX + ['opn10'])
q = wp[wp.fd < 10]; run('O2c 前の建物まで10 m未満の住戸だけ', q, 'y', WA + EX + BASE, ['wa_5'] + EX)
q = wp[wp.fd >= 30]; run('O2d 前が30 m以上開けた住戸だけ・10 dBあたり', q, 'y', WA + ['sun', 'L10', 'opn10'] + BASE, ['sun', 'L10', 'opn10'])
P('\n完了。この open_J.txt を返送してください。'); out.close()
