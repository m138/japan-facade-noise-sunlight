# -*- coding: utf-8 -*-
# Descriptive statistics of the within-building differences in estimated noise and sunlight (no regression).
"""本研究 統合稿 要旨・4.1の記述統計（回帰はしません）：同じ建物の中の推計騒音と冬至の日照の差を、
住戸の階に応じた高さの値（20_joint.py と同じ値）で集計します。
使い方: python src/22_range.py work_tokyo sunJ plateauH
        python src/22_range.py work_osaka sunJ plateauH
出力: 作業フォルダの range_J.txt（これを返送してください）。集計値だけで、個々の物件の情報は含みません。
標本は二つ：A＝PLATEAUに対応づいた全住戸×年（騒音の値あり）、B＝表2の共通標本（掲載期間が1〜365日）。"""
import sys, os, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jload import load
W, PS = sys.argv[1], sys.argv[2]; PH = sys.argv[3] if len(sys.argv) > 3 else None
out = open(f'{W}/range_J.txt', 'w', encoding='utf-8')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); out.write(s + '\n'); out.flush()
P('=== 本研究 同じ建物の中の騒音・日照の差（range_J）===')
wp, CB, CBK, KN, HN = load(W, PS, PH, P)
if not HN: P('騒音の表がないため実行できません（3つ目に plateauH のフォルダを指定してください）'); out.close(); sys.exit(1)
def q(v, p): return float(np.percentile(v, p)) if len(v) else float('nan')
def desc(v, u):
    v = np.asarray(v, float)
    return (f'棟数 {len(v)} ／中央値 {q(v, 50):.2f} {u} ／四分位 {q(v, 25):.2f}〜{q(v, 75):.2f} ／平均 {np.mean(v) if len(v) else float("nan"):.2f} '
            f'／90%点 {q(v, 90):.2f}')
def block(w, lab):
    P(f'\n===== 標本{lab}：住戸×年 {len(w)} ／建物 {w.bid.nunique()} =====')
    # 騒音の区分ごとの住戸の割合
    cut = pd.cut(w.LuH, [0, 50, 55, 60, 65, 200], right=False, labels=['50未満', '50〜55', '55〜60', '60〜65', '65以上'])
    sh = cut.value_counts(normalize=True, sort=False) * 100
    P('  R0 窓側の推計騒音の区分ごとの住戸×年の割合（%）：' + '、'.join(f'{k} {v:.1f}' for k, v in sh.items()))
    sv = w.window_angle.isin([4, 5, 6])
    cs = pd.cut(w.sun[sv], [-1, 0.001, 2, 4, 99], right=False, labels=['0時間', '0〜2', '2〜4', '4以上'])
    P('     南東〜南西向きの冬至の日照の区分の割合（%）：' + '、'.join(f'{k} {v:.1f}' for k, v in (cs.value_counts(normalize=True, sort=False) * 100).items()))
    # 騒音：異なる窓方位の募集がある建物
    g = w.groupby('bid').agg(n=('LuH', 'size'), ndir=('window_angle', 'nunique'), lo=('LuH', 'min'), hi=('LuH', 'max'))
    g['rng'] = g.hi - g.lo; m = g[g.ndir >= 2]
    P('  R1 異なる窓方位の募集がある建物:', len(m), '／住戸×年', int(m.n.sum()))
    P('  R2 その建物の住戸間の推計騒音の差（最大−最小、階に応じた高さ、1棟1票）:', desc(m.rng, 'dB'))
    for th in (60, 65):
        mm = m[m.hi >= th]; P(f'     うち少なくとも1戸が{th} dB以上の建物:', desc(mm.rng, 'dB'), '／住戸×年', int(mm.n.sum()))
    # 同じ階で窓方位の異なる住戸（階による高さの違いを除いた外壁面の差）
    w2 = w.assign(fk=w.room_kaisuu.fillna(-99))
    h = w2.groupby(['bid', 'fk']).agg(ndir=('window_angle', 'nunique'), lo=('LuH', 'min'), hi=('LuH', 'max'))
    h = h[h.ndir >= 2]; h['rng'] = h.hi - h.lo
    hb = h.groupby('bid').agg(rng=('rng', 'max'), hi=('hi', 'max'))
    P('  R3 同じ階に窓方位の異なる募集がある建物（階ごとの差の最大、1棟1票）:', desc(hb.rng, 'dB'))
    mm = hb[hb.hi >= 65]; P('     うち少なくとも1戸が65 dB以上の建物:', desc(mm.rng, 'dB'))
    # 日照：南東〜南西向きの募集が2戸以上ある建物
    s = w[sv].groupby('bid').agg(n=('sun', 'size'), lo=('sun', 'min'), hi=('sun', 'max')); s = s[s.n >= 2]; s['rng'] = s.hi - s.lo
    P('  R4 南東〜南西向きの募集が2戸以上ある建物の、住戸間の冬至の日照の差（最大−最小）:', desc(s.rng, '時間'), f'／1時間以上の割合 {100 * np.mean(s.rng >= 1):.1f}%')
    # 騒音の高い面に募集がある建物での日照の差（南東〜南西向き）
    s65 = s[s.index.isin(g.index[g.hi >= 65])]
    P('     うち65 dB以上の住戸の募集もある建物:', desc(s65.rng, '時間'))
block(wp, 'A（PLATEAUに対応づいた全住戸×年）')
block(wp[wp.ldays.notna()].reset_index(drop=True), 'B（表2の共通標本）')
P('\n完了。この range_J.txt を返送してください。'); out.close()
