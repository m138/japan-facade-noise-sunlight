# -*- coding: utf-8 -*-
# Extract the text fields of the listings and flag mentions of sunlight or daylight. Needs the licensed listing data.
"""本研究 ステップ1：掲載期間データから、こだわり・タグなどの列を取り出す（日当たりの記載の有無など）。
使い方: python src/17_tags_extract.py bukken_rent_v1.0.1.tsv.bz2 work_tokyo work_osaka
  2つ目以降は 01_extract.py で作った作業フォルダ（いくつでも可）。圧縮ファイルを1回だけ読みます（30〜60分）。
出力: 各作業フォルダの tags.parquet（手元にとどめる）と、1つ目の作業フォルダの tags_inspect.txt（集計だけ。これを返送してください）。
方法: 01_extract.py で使っていない列のうち文字の列を対象に、
  (1) 文字の記載に「日当」「日あたり」「陽当」「採光」（日当たりの記載）、「南向」「南面」「南側」（南向きの記載）があるかの印、
  (2) タグがコードの並び（短い記号の列挙）の場合は、各コードについて南向き（南東〜南西）の住戸での出現率の比を集計し、
      比の大きいコード上位5つの有無を印として残す（どれが「日当たり良好」かは仕様書のコード表で確認）。"""
import sys, os, re, collections, numpy as np, pandas as pd
RAW = sys.argv[1]; WS = sys.argv[2:]; out = open(f'{WS[0]}/tags_inspect.txt', 'w', encoding='utf-8')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); out.write(s + '\n'); out.flush()
USED = {'id', 'pub_start_date', 'pub_end_date', 'building_id', 'unit_id', 'bukken_type', 'all_number', 'addr1_1', 'addr1_2', 'addr1_2_name', 'addr2_name',
        'walk_distance1', 'bus_time1', 'land_youto', 'house_kouzou', 'house_area', 'house_kaisuu', 'kenchiku_date', 'flg_new', 'room_kaisuu',
        'window_angle', 'madori_number_all', 'madori_kind_all', 'money_room', 'money_kyoueki', 'money_combo', 'nl', 'el'}
head = pd.read_csv(RAW, sep='\t', nrows=2000, dtype=str, quoting=3, compression='infer')
P('=== 本研究 タグの確認（tags_inspect）===')
P('全列数', len(head.columns)); P('列名:', ', '.join(head.columns))
cand = [c for c in head.columns if c not in USED and head[c].notna().mean() > 0.01 and pd.to_numeric(head[c], errors='coerce').notna().mean() < 0.95]
cand = cand + [c for c in head.columns if c.startswith('tokuchou') and c not in cand]   # 特徴の列は数値に見えても対象にする
P('対象にする文字の列:', cand)
ads = {}
# 突き合わせの鍵：建物ID・住戸IDは桁が大きく数値にすると丸めで重なるため、掲載日・賃料・面積・階・向きも鍵に加える
KEY = ['building_id', 'unit_id', 'pub_start_date', 'pub_end_date', 'money_room', 'house_area', 'room_kaisuu', 'window_angle']
NUMK = ['building_id', 'unit_id', 'money_room', 'house_area', 'room_kaisuu', 'window_angle']
for W in WS:
    a = pd.read_parquet(f'{W}/ads.parquet', columns=KEY); ads[W] = a; P('作業フォルダ', W, '広告', len(a), '／突き合わせの鍵が重複する広告', int(a.duplicated(KEY, keep=False).sum()))
bset = set(pd.concat([a.building_id for a in ads.values()]).dropna().astype('int64'))
SUN = re.compile('日当|日あたり|陽当|陽あたり|ひあたり|採光'); SOUTH = re.compile('南向|南面|南側|南東向|南西向')
SPLIT = re.compile(r'[,、;；|/／\s:]+')
keep = []; n_all = 0; tokc = collections.defaultdict(collections.Counter); toks = collections.defaultdict(collections.Counter); nS = 0; nT = 0
codecols_all = []; hits = collections.Counter(); hitsS = collections.Counter()
import pickle
CACHE = f'{WS[0]}/tags_cache.pkl'   # 読み込み結果の一時保存（2回目からは圧縮ファイルを読まない）
if os.path.exists(CACHE):
    K, hits, hitsS, tokc, toks, nS, nT, n_all = pickle.load(open(CACHE, 'rb')); P('一時保存から読み込みました:', CACHE)
else:
    for ch in pd.read_csv(RAW, sep='\t', usecols=list(dict.fromkeys(KEY + cand)), dtype=str, quoting=3, chunksize=500000, compression='infer', on_bad_lines='skip'):
        n_all += len(ch); b = pd.to_numeric(ch.building_id, errors='coerce'); ch = ch[b.isin(bset)].copy()
        if not len(ch): print('read', n_all, flush=True); continue
        wa = pd.to_numeric(ch.window_angle, errors='coerce').values; south = np.isin(wa, [4, 5, 6])
        txt = ch[cand].fillna('').astype(str).agg(' '.join, axis=1)
        ch['t_sun'] = txt.str.contains(SUN).astype(np.int8); ch['t_south'] = txt.str.contains(SOUTH).astype(np.int8)
        for c in cand:
            hits[c] += int(ch[c].fillna('').str.contains(SUN).sum()); hitsS[c] += int(ch[c].fillna('').str.contains(SOUTH).sum())
        # コードの並びの列：短い記号の出現を数える（最初の約100万件）
        codecols = [c for c in cand if ch[c].dropna().str.len().median() < 400]
        codecols_all = sorted(set(codecols_all) | set(codecols))
        if nT < 1000000:
            for c in codecols:
                for v, s in zip(ch[c].fillna('').values, south):
                    tk = set(t for t in SPLIT.split(v) if 0 < len(t) <= 12)
                    tokc[c].update(tk)
                    if s: toks[c].update(tk)
            nS += int(south.sum()); nT += len(ch)
        for c in NUMK: ch[c] = pd.to_numeric(ch[c], errors='coerce')
        keep.append(ch[KEY + ['t_sun', 't_south'] + [c for c in cand if c.startswith('tokuchou')]].copy()); print('read', n_all, 'kept', sum(len(k) for k in keep), flush=True)
    K = pd.concat(keep, ignore_index=True); del keep
    pickle.dump((K, hits, hitsS, tokc, toks, nS, nT, n_all), open(CACHE, 'wb'))
P('\n読んだ行', n_all, '／作業フォルダの建物の行', len(K))
P('\n--- 列ごと：日当たりの記載・南向きの記載がある行数 ---')
for c in cand: P(f'  {c}: 日当たり {hits[c]} ／南向き {hitsS[c]}')
P('\n全体：日当たりの記載あり', int(K.t_sun.sum()), f'（{100*K.t_sun.mean():.1f}%）／南向きの記載あり', int(K.t_south.sum()), f'（{100*K.t_south.mean():.1f}%）')
# コードの南向きでの出現率の比
P('\n--- コードごとの出現（最初の約100万件、出現1,000件以上、南向きでの出現率÷全体の出現率の大きい順に上位25）---  南向きの割合（全体）', round(nS / max(nT, 1), 3))
top = []
for c in tokc:
    for t, n in tokc[c].items():
        if n >= 1000: top.append((toks[c][t] / n / max(nS / nT, 1e-9), c, t, n))
top.sort(reverse=True)
for r, c, t, n in top[:25]: P(f'  {c}:{t}  件数 {n}  比 {r:.2f}')
P('\n--- 出現の多いコード（上位40、列:コード 件数）---')
allc = sorted(((n, c, t) for c in tokc for t, n in tokc[c].items()), reverse=True)[:40]
P('  ' + ' ／ '.join(f'{c}:{t} {n}' for n, c, t in allc))
SEL = [(c, t) for _, c, t, _ in top if c in K.columns][:5]   # 特徴の列（tokuchou）の語句から選ぶ
for j, (c, t) in enumerate(SEL):
    K[f'code{j+1}'] = K[c].fillna('').map(lambda v, t=t: int(t in set(SPLIT.split(v)))).astype(np.int8)
P('\n印として残したコード:', {f'code{j+1}': f'{c}:{t}' for j, (c, t) in enumerate(SEL)})
TK = [c for c in cand if c.startswith('tokuchou')]
for c in TK:
    v = K[c].dropna().astype(str); P(f'\n--- {c}：値のある行 {len(v)}、文字数の中央値 {v.str.len().median()}、多い値の上位20 ---'); P('  ' + ' ／ '.join(f'{x} {n}' for x, n in v.value_counts().head(20).items()))
F = ['t_sun', 't_south'] + [f'code{j+1}' for j in range(len(SEL))]
RAWC = TK
K = K.groupby(KEY, dropna=False).agg({**{f: 'max' for f in F}, **{c: 'first' for c in RAWC}}).reset_index()
for c in RAWC: K[c] = K[c].fillna('').astype(str)
for W, a in ads.items():
    m = a.merge(K, on=KEY, how='left')
    o = m[F].fillna(0).astype(np.int8)
    for k in KEY: o[k] = m[k].values
    for c in RAWC: o['raw_' + c] = m[c].fillna('').astype(str)
    o.to_parquet(f'{W}/tags.parquet', index=False)
    P(f'{W}: 対応づいた広告 {int(m.t_sun.notna().sum())} ／ {len(m)}（行数が増えていないか確認：結合前 {len(a)}）、日当たりの記載 {100*m.t_sun.fillna(0).mean():.1f}%')
P('\n（一時保存 tags_cache.pkl は、うまくいったら削除してかまいません）')
P('\n完了。続けて python src/18_tags_regress.py を実行してください。'); out.close()
