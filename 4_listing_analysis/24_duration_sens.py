# -*- coding: utf-8 -*-
# Sensitivity analyses with other definitions of listing duration.
"""本研究 広告掲載期間の定義を変えた感度分析。
使い方（東京・大阪は騒音つき）: python src/24_duration_sens.py work_tokyo sunJ 東京 plateauH
                               python src/24_duration_sens.py work_osaka sunJ 大阪 plateauH
       （他の5都市は騒音なし）: python src/24_duration_sens.py work_sapporo sunJ 札幌   （仙台・名古屋・広島・福岡も同じ）
出力: 作業フォルダの duration_J.txt（これを返送してください）。集計表だけで、個々の物件の情報は含みません。
定義：A＝現在（その年の最初の広告の開始〜同じ広告の終了）、B＝連なった広告（次の広告が30日以内に始まればつなぐ）の最初の開始〜最後の終了、
C＝Bからデータ最終日に掲載中だったものを除く、D＝Aから同じく除く、E＝Aで2020年以降に始まった広告だけ、F＝Aで広告が1件だけの住戸×年。いずれも1〜365日。"""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jload import load, feols
W, PS, CITY = sys.argv[1], sys.argv[2], sys.argv[3]; PH = sys.argv[4] if len(sys.argv) > 4 else None
out = open(f'{W}/duration_J.txt', 'w', encoding='utf-8')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); out.write(s + '\n'); out.flush()
P(f'=== 本研究 掲載期間の定義の感度分析（duration_J）: {CITY} ===')
wp, CB, CBK, KN, HN = load(W, PS, PH, P)
WA = [c for c in CB if c.startswith('wa_')]; BASE = [c for c in CB if not c.startswith('wa_')]
P('窓の向きのダミーは北が基準（wa_5＝真南）')
LA = 'ldays_first' if 'ldays_first' in wp else 'ldays'   # 定義Aの列（ldays_first があればそれ、なければ ldays）
DEF = {'A': (LA, np.ones(len(wp), bool)), 'B': ('ldays_ep', np.ones(len(wp), bool)), 'C': ('ldays_ep', wp.cens.values == 0),
       'D': (LA, wp.cens.values == 0), 'E': (LA, wp.year.values >= 2020), 'F': (LA, wp.nads.values == 1)}
LAB = {'A': '現在の定義（最初の広告のみ）', 'B': '連なった広告（30日以内の再掲載をつなぐ）', 'C': 'Bから最終日に掲載中を除く',
       'D': 'Aから最終日に掲載中を除く', 'E': 'Aで2020年以降に始まった広告', 'F': 'Aで広告が1件だけの住戸×年'}
P('\n===== 記述 =====')
P(f'  住戸×年 {len(wp)} ／広告が2件以上 {100*(wp.nads >= 2).mean():.1f}% ／最終日に掲載中 {100*wp.cens.mean():.2f}%')
for k, (v, m) in DEF.items():
    dd = np.exp(wp.loc[m, v].dropna())
    P(f'  {k} {LAB[k]}: 住戸×年 {len(dd)} ／日数の中央値 {float(dd.median()):.0f} ／四分位 {float(dd.quantile(.25)):.0f}〜{float(dd.quantile(.75)):.0f}')
a = wp[wp[LA].notna() & wp.ldays_ep.notna()]
P(f'  AとBの両方がある住戸×年での相関（対数）: {np.corrcoef(a[LA], a.ldays_ep)[0, 1]:.3f}')
def run(tag, df, y, X, keys, cl):
    r, n, ng, nc = feols(df, y, X, 'bid', cl=cl)
    P(f'--- {tag} | N={n} 建物={ng} クラスタ（{cl}）={nc}')
    for k in keys:
        if k in r.index:
            P(f'  {k:8s} {100*r.b[k]:8.3f}%  (SE {100*r.se[k]:.3f})')
            P(f'RESULT,{CITY},{tag.split()[0]},{cl},{k},{100*r.b[k]:.4f},{100*r.se[k]:.4f},{n},{ng}')
for k, (v, m) in DEF.items():
    q = wp[m & wp[v].notna().values]
    P(f'\n===== 定義{k}：{LAB[k]} =====')
    run(f'{k}-M1 窓の向き＋家賃', q, v, WA + ['y'] + BASE, ['wa_5'], 'muni')
    run(f'{k}-M2 窓の向き＋日照＋家賃', q, v, WA + ['sun', 'y'] + BASE, ['wa_5', 'sun'], 'muni')
    run(f'{k}-M2 窓の向き＋日照＋家賃（250 m）', q, v, WA + ['sun', 'y'] + BASE, ['sun'], 'mesh250')
    if HN:
        run(f'{k}-M4 窓の向き＋日照＋騒音＋家賃', q, v, WA + ['sun'] + HN + ['y'] + BASE, ['wa_5', 'sun'] + HN, 'muni')
P('\n完了。この duration_J.txt を返送してください。'); out.close()
