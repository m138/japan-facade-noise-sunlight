# -*- coding: utf-8 -*-
# The sunlight model fixed in advance, estimated in the same form for each of the seven cities.
"""本研究 7都市の日照の比較（事前に定めた式）。札幌・仙台・東京23区・名古屋・大阪市・広島・福岡で同じ式を推定します。
使い方: python src/21_city7.py work_sendai sunJ 仙台
  1つ目は 04_plateau.py または 04b_plateau_sun.py を実行した作業フォルダ、2つ目は *_sunJ.parquet のフォルダ、3つ目は都市名（出力の見出し）。
出力: 作業フォルダの city7_J.txt（これを返送してください）。集計表だけで、個々の物件の情報は含みません。
主な標準誤差は250 m四方でクラスタ化（区の数が少ない都市でも同じ基準にするため）。区（市区町村）クラスタの値も併記します。"""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jload import load, feols
W, PS, CITY = sys.argv[1], sys.argv[2], sys.argv[3]
out = open(f'{W}/city7_J.txt', 'w', encoding='utf-8')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); out.write(s + '\n'); out.flush()
P(f'=== 本研究 7都市の日照の比較（city7_J）: {CITY} ===')
wp, CB, CBK, KN, HN = load(W, PS, None, P)
WA = [c for c in CB if c.startswith('wa_')]; BASE = [c for c in CB if not c.startswith('wa_')]
P('住戸×年', len(wp), '／建物', wp.bid.nunique(), '／区（市区町村）', wp.muni.nunique(), '／250 m四方', wp.mesh250.nunique())
south = wp.window_angle.isin([4, 5, 6]).values; north = wp.window_angle.isin([8, 1, 2]).values
fl = wp.room_kaisuu.values
P('南東〜南西向きの冬至の日照 平均（0時間の割合）：', '／'.join(f'{lab} {wp.sun[south & m].mean():.2f}（{(wp.sun[south & m] < 0.001).mean()*100:.0f}%）' for lab, m in [('1階', fl <= 1), ('2〜3階', (fl >= 2) & (fl <= 3)), ('4階以上', fl >= 4)]))
def run(tag, df, y, X, keys):
    a = feols(df, y, X, 'bid', cl='mesh250'); b = feols(df, y, X, 'bid', cl='muni')
    r, n, ng, nc = a; rb = b[0]
    P(f'\n--- {tag} | N={n} 建物={ng} 250 m四方={nc} 区={b[3]}')
    for k in keys:
        if k in r.index:
            P(f'  {k:10s} {100*r.b[k]:8.3f}%  (SE 250 m {100*r.se[k]:.3f} ／ 区 {100*rb.se[k]:.3f})')
            P(f'RESULT,{CITY},{tag.split()[0]},{k},{100*r.b[k]:.4f},{100*r.se[k]:.4f},{100*rb.se[k]:.4f},{n},{ng}')
# 事前に定めた式（2026-12-07）
run('C1 窓の向きのみ（基準=北）', wp, 'y', WA + BASE, ['wa_4', 'wa_5', 'wa_6', 'wa_3', 'wa_7'])
run('C2 窓の向き＋冬至の日照（1時間あたり）', wp, 'y', WA + ['sun'] + BASE, ['sun', 'wa_5'])
run('C3 表示と実際（基準=北・北東・北西）', wp, 'y', KN + CBK, KN)
wp['sunSx'] = wp.sunS
run('C4 偽薬：北向きの住戸×同じ高さの南面の日照', wp[north], 'y', ['sunSx'] + BASE, ['sunSx'])
run('C5 冬至の日照＋夏至14〜18時の西日', wp, 'y', WA + ['sun', 'wst'] + BASE, ['sun', 'wst'])
q = wp[wp.ldays.notna()]
run('C6 掲載期間：窓の向き＋冬至の日照＋家賃', q, 'ldays', WA + ['sun', 'y'] + BASE, ['sun', 'wa_5'])
run('C7 掲載期間：表示と実際＋家賃', q, 'ldays', KN + ['y'] + CBK, KN)
P('\n完了。この city7_J.txt を返送してください。'); out.close()
