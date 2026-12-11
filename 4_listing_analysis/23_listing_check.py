# -*- coding: utf-8 -*-
# Counts for the definition of listing duration: apartments with more than one listing in a year and listings still active at the end of the data.
"""本研究 3.1用の確認（回帰はしません）：同じ住戸・同じ年に複数の広告がある場合の掲載期間のまとめ方と、
データの期間の終わりに掲載中だった広告の扱いを集計します。
使い方: python src/23_listing_check.py work_tokyo
        python src/23_listing_check.py work_osaka
出力: 作業フォルダの listing_J.txt（これを返送してください）。集計値だけで、個々の物件の情報は含みません。
標本の条件（家賃・面積・築年の範囲、住戸のまとめ方）は jload.py と同じです。"""
import sys, os, numpy as np, pandas as pd
W = sys.argv[1]; out = open(f'{W}/listing_J.txt', 'w', encoding='utf-8')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); out.write(s + '\n'); out.flush()
P('=== 本研究 掲載期間の定義の確認（listing_J）===')
d = pd.read_parquet(f'{W}/ads.parquet')
P('ads.parquet の列に pub_end_date があるか:', 'pub_end_date' in d.columns)
raw_end = d.pub_end_date.astype(str).str.strip()
P('掲載終了日の値の例（多い順の上位5つ、日付以外の文字列の確認用）:', raw_end.value_counts().head(5).to_dict())
d['start'] = pd.to_datetime(d.pub_start_date, errors='coerce'); d['end'] = pd.to_datetime(d.pub_end_date, errors='coerce')
d['year'] = d.start.dt.year
d['age'] = d.year + (d.start.dt.month - 1) / 12 - (d.kenchiku_date // 100 + (d.kenchiku_date % 100 - 1) / 12)
d['rent'] = d.money_combo.where(d.money_combo > 0, d.money_room.fillna(0) + d.money_kyoueki.fillna(0))
d = d[(d.rent >= 10000) & (d.rent <= 1000000) & (d.house_area >= 10) & (d.house_area <= 200) & (d.age >= -1) & (d.age <= 70) & d.year.between(2018, 2024)].copy()
d['ppm'] = d.rent / d.house_area; d = d[(d.ppm >= 400) & (d.ppm <= 12000) & d.window_angle.between(1, 8)].copy()
P('\n===== L1. 広告単位（jload と同じ抽出条件、窓の向きあり）=====')
P('  広告数:', len(d))
P('  掲載開始日の範囲:', d.start.min().date() if d.start.notna().any() else '-', '〜', d.start.max().date() if d.start.notna().any() else '-')
P('  掲載終了日の範囲:', d.end.min().date() if d.end.notna().any() else '-', '〜', d.end.max().date() if d.end.notna().any() else '-')
P(f'  掲載終了日が空・日付でない広告: {int(d.end.isna().sum())}（{100 * d.end.isna().mean():.2f}%）')
emax = d.end.max()
for lab, dt in [('データの最終日（終了日の最大値）', emax), ('2024-03-31', pd.Timestamp('2024-03-31'))]:
    m = d.end == dt; P(f'  終了日が{lab}の広告: {int(m.sum())}（{100 * m.mean():.2f}%）')
for k in range(1, 4):
    dt = emax - pd.Timedelta(days=k); m = d.end == dt; P(f'    参考：最終日の{k}日前に終了: {int(m.sum())}')
d['days'] = (d.end - d.start).dt.days
P('  掲載日数の分布: 0日以下', int((d.days <= 0).sum()), '／1〜365日', int(d.days.between(1, 365).sum()), '／366日以上', int((d.days > 365).sum()), '／欠測', int(d.days.isna().sum()))
q = d.days[d.days.between(1, 365)]
P('  1〜365日の広告の掲載日数: 中央値', float(q.median()) if len(q) else '-', '／四分位', float(q.quantile(.25)) if len(q) else '-', '〜', float(q.quantile(.75)) if len(q) else '-')
# jload と同じ住戸のまとめ方
d['ukey'] = pd.util.hash_pandas_object(pd.DataFrame({'a': d.bid.values, 'b': d.room_kaisuu.fillna(-99).values, 'c': d.house_area.round(1).values, 'e': d.window_angle.fillna(0).values, 'f': d.madori_number_all.fillna(0).values}), index=False).values
d = d.sort_values('start')
g = d.groupby(['ukey', 'year'])
u = g.agg(n=('start', 'size'), s0=('start', 'first'), e0=('end', 'first'), smax=('start', 'max'), s1=('start', lambda v: v.iloc[1] if len(v) > 1 else pd.NaT), emax=('end', 'max'), dsum=('days', lambda v: v[v.between(1, 365)].sum()))
u['first'] = (u.e0 - u.s0).dt.days; u['span'] = (u.emax - u.s0).dt.days
P('\n===== L2. 住戸×年（jload と同じまとめ方）=====')
P('  住戸×年:', len(u))
P('  広告の数の分布: 1件', int((u.n == 1).sum()), f'（{100 * (u.n == 1).mean():.1f}%）／2件', int((u.n == 2).sum()), '／3件以上', int((u.n >= 3).sum()))
P('  現在の定義＝その年に最初に始まった広告の、掲載開始日から同じ広告の掲載終了日までの日数（1〜365日を分析に使う）')
P(f'    最初の広告の掲載日数が1〜365日の住戸×年: {int(u["first"].between(1, 365).sum())}（{100 * u["first"].between(1, 365).mean():.1f}%）')
m = u.n >= 2
if m.any():
    w = u[m & u['first'].between(1, 365)]
    P('  広告が2件以上の住戸×年（最初の広告が1〜365日のもの）:', len(w))
    P('    最初の広告の日数 中央値', float(w['first'].median()), '／最初の開始から最後の終了まで 中央値', float(w.span.median()), '／1〜365日の広告の日数の合計 中央値', float(w.dsum.median()))
    P(f'    2件目以降の広告が最初の広告の終了から30日以内に始まる割合: {100 * ((pd.to_datetime(w.s1) - w.e0).dt.days.le(30)).mean():.1f}%' if len(w) else '')
P('\n===== L3. データの最終日に掲載中だった広告（右側の打ち切り）=====')
cens = (u.e0 == emax)
P(f'  最初の広告の終了日がデータの最終日（{emax.date() if pd.notna(emax) else "-"}）の住戸×年: {int(cens.sum())}（{100 * cens.mean():.2f}%）')
P(f'    そのうち掲載日数が1〜365日で分析に入るもの: {int((cens & u["first"].between(1, 365)).sum())}')
for yr in sorted(u.index.get_level_values('year').unique()):
    uu = u.xs(yr, level='year'); P(f'    {yr}年: 住戸×年 {len(uu)} ／最終日に掲載中 {100 * (uu.e0 == emax).mean():.2f}% ／1〜365日 {100 * uu["first"].between(1, 365).mean():.1f}%')
P('\n完了。この listing_J.txt を返送してください。'); out.close()
