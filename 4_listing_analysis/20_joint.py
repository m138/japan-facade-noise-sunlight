# -*- coding: utf-8 -*-
# Window orientation, sunlight, and noise entered separately and jointly, for asking rent and listing duration (within buildings).
"""本研究 統合稿の主解析：同じ建物の中で、窓の向き・推計日照・推計夜間騒音を別々に入れた場合と同時に入れた場合の比較。
使い方: python src/20_joint.py work_tokyo sunJ plateauH
        python src/20_joint.py work_osaka sunJ plateauH
  （19_hetero.py と同じ3つのフォルダ。jload.py を src に置いてください）
出力: 作業フォルダの joint_J.txt（これを返送してください）。集計表だけで、個々の物件の情報は含みません。
目的変数は募集家賃（対数）と広告掲載期間（日数の対数、1〜365日）。どちらも同じ住戸×年（両方の値がある共通標本）で、同じ順序の式を推定します。"""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jload import load, feols, show
W, PS = sys.argv[1], sys.argv[2]; PH = sys.argv[3] if len(sys.argv) > 3 else None
out = open(f'{W}/joint_J.txt', 'w', encoding='utf-8')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); out.write(s + '\n'); out.flush()
P('=== 本研究 窓の向き・日照・騒音の同時推定（joint_J）===')
wp, CB, CBK, KN, HN = load(W, PS, PH, P)
if not HN: P('騒音の表がないため実行できません（3つ目に plateauH のフォルダを指定してください）'); out.close(); sys.exit(1)
# 共通標本：家賃・掲載期間・日照・騒音がそろう住戸×年
wp = wp[wp.ldays.notna()].reset_index(drop=True)
wp['L10'] = (wp.LuH.clip(lower=40) - 40) / 10   # 40 dBを超える分（10 dBあたり）
wp['sunXH60'] = wp.sun * ((wp.LuH >= 60).astype(float))
WA = [c for c in CB if c.startswith('wa_')]; BASE = [c for c in CB if not c.startswith('wa_')]
P('共通標本の住戸×年', len(wp), '／建物', wp.bid.nunique())
DN = {1: '北', 2: '北東', 3: '東', 4: '南東', 5: '南', 6: '南西', 7: '西', 8: '北西'}
P('窓の向きのダミーは北が基準：', ', '.join(f'wa_{k}={DN[k]}' for k in range(2, 9)))

P('\n===== D. 記述：騒音の区分ごとの日照（同じ住戸×年）=====')
south = wp.window_angle.isin([4, 5, 6])
for lab, m in [('全住戸', np.ones(len(wp), bool)), ('南東〜南西向き', south.values)]:
    z = wp[m]; cut = pd.cut(z.LuH, [0, 50, 55, 60, 65, 200], right=False, labels=['50未満', '50〜55', '55〜60', '60〜65', '65以上'])
    g = z.groupby(cut, observed=False).sun.agg(['size', 'mean', 'median'])
    P(f'  {lab}: 騒音の区分ごとの冬至の日照 平均（中央値）［件数］')
    for k, r in g.iterrows(): P(f'    {k:8s} {r["mean"]:.2f}（{r["median"]:.2f}）［{int(r["size"])}］')
for lab, m in [('全住戸', np.ones(len(wp), bool)), ('南東〜南西向き', south.values)]:
    z = wp[m]; a = z.sun - z.groupby('bid').sun.transform('mean'); b = z.LuH - z.groupby('bid').LuH.transform('mean')
    P(f'  {lab}: 日照と騒音の相関 全体 {np.corrcoef(z.sun, z.LuH)[0,1]:.3f} ／ 同じ建物の中（建物平均からのずれ） {np.corrcoef(a, b)[0,1]:.3f}')

KEY = WA + ['sun'] + HN + ['L10', 'sunXH60']
SPEC = [('M1 窓の向きのみ', WA), ('M2 窓の向き＋日照', WA + ['sun']), ('M3 窓の向き＋騒音の区分', WA + HN),
        ('M4 窓の向き＋日照＋騒音の区分（主）', WA + ['sun'] + HN), ('M5 窓の向き＋日照＋騒音（10 dBあたり）', WA + ['sun', 'L10']),
        ('M6 M4＋日照×60 dB以上', WA + ['sun', 'sunXH60'] + HN)]
for yv, lab, extra in [('y', '募集家賃（対数）', []), ('ldays', '広告掲載期間（日数の対数）、家賃を調整', ['y'])]:
    P(f'\n===== {lab}：同じ建物の中（建物固定効果）、標準誤差は市区町村クラスタ =====')
    for t, X in SPEC:
        show(P, f'{yv} {t}', feols(wp, yv, X + extra + BASE, 'bid'), [k for k in KEY if k in X])
    P(f'\n----- {lab}：参考 M4 の標準誤差を250 m四方でクラスタ化 -----')
    show(P, f'{yv} M4（250 mクラスタ）', feols(wp, yv, WA + ['sun'] + HN + extra + BASE, 'bid', cl='mesh250'), ['wa_5', 'sun'] + HN)
    P(f'\n----- {lab}：参考 建物の違いを含める（250 m四方の固定効果）-----')
    for t, X in [SPEC[0], SPEC[1], SPEC[2], SPEC[3]]:
        show(P, f'{yv} {t}（250 m四方）', feols(wp, yv, X + extra + BASE, 'mesh250'), [k for k in KEY if k in X])
P('\n完了。この joint_J.txt を返送してください。'); out.close()
