# Step 1: extract the columns that are needed from the listing data and make the list of listed buildings. Needs the licensed listing data.
"""Step 1（第2版）. LIFULL HOME'S 掲載期間データ（賃貸 bukken_rent または売買 bukken_sale）から必要な列だけを取り出し、座標の測地系を判定して建物の一覧を作る。
使い方: python 01_extract.py  <bukken_rent または bukken_sale の tsv.bz2 のパス>  <作業フォルダ>  [都道府県コード（例 27、複数は 11,12,13,14 のようにカンマ区切り。省略または all で全国）]
出力（作業フォルダ内、手元にとどめるファイル）: ads.parquet（募集広告）, buildings.parquet（建物の座標）, log_01.txt"""
import sys, os, re, unicodedata, numpy as np, pandas as pd, pyproj
RAW, W = sys.argv[1], sys.argv[2]; PREF = [int(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 and sys.argv[3] not in ('all', '0') else None
KIT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); os.makedirs(W, exist_ok=True)
log = open(f'{W}/log_01.txt', 'w', encoding='utf-8')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s, flush=True); log.write(s + '\n'); log.flush()
COLS = ['id', 'pub_start_date', 'pub_end_date', 'building_id', 'unit_id', 'bukken_type', 'all_number', 'addr1_1', 'addr1_2', 'addr1_2_name', 'addr2_name',
        'walk_distance1', 'bus_time1', 'land_youto', 'house_kouzou', 'house_area', 'house_kaisuu', 'kenchiku_date', 'flg_new', 'room_kaisuu',
        'window_angle', 'madori_number_all', 'madori_kind_all', 'money_room', 'money_kyoueki', 'money_combo', 'nl', 'el']
head = pd.read_csv(RAW, sep='\t', nrows=5, dtype=str, quoting=3, compression='infer')
miss = [c for c in COLS if c not in head.columns]
if miss: P('列が見つかりません:', miss, '\nファイルの先頭行の列名:', list(head.columns)[:30]); sys.exit(1)
parts = []; n_all = 0
for ch in pd.read_csv(RAW, sep='\t', usecols=COLS, dtype=str, quoting=3, chunksize=500000, compression='infer', on_bad_lines='skip'):
    n_all += len(ch)
    ch = ch[ch.bukken_type.isin(['3101', '3102', '1301', '1302', '1303', '1304', '1305', '1306'])]
    if PREF is not None: ch = ch[pd.to_numeric(ch.addr1_1, errors='coerce').isin(PREF)]
    for c in COLS:
        if c not in ('id', 'pub_start_date', 'pub_end_date', 'addr1_2_name', 'addr2_name'): ch[c] = pd.to_numeric(ch[c], errors='coerce')
    ch = ch.drop(columns='id'); parts.append(ch); print('read', n_all, 'kept', sum(len(p) for p in parts), flush=True)
d = pd.concat(parts, ignore_index=True); del parts
MODE = 'sale' if (d.bukken_type < 2000).mean() > 0.5 else 'rent'; open(f'{W}/mode.txt', 'w').write(MODE)
P('種類:', '売買マンション' if MODE == 'sale' else '賃貸マンション・アパート')
P('全レコード', n_all, '／対象の物件' + (f'（都道府県{PREF}）' if PREF else ''), len(d))
d = d[np.isfinite(d.nl) & np.isfinite(d.el) & (d.nl > 0) & (d.el > 0)].copy(); P('座標あり', len(d))
# --- 座標の単位と測地系の判定 ---
if d.nl.median() > 1000: d['lat_raw'] = d.nl / 3600000.0; d['lon_raw'] = d.el / 3600000.0; P('座標の単位: ミリ秒（÷3,600,000）')
else: d['lat_raw'] = d.nl; d['lon_raw'] = d.el; P('座標の単位: 度')
d = d[(d.lat_raw > 24) & (d.lat_raw < 46) & (d.lon_raw > 122) & (d.lon_raw < 146)].copy()
tr = pyproj.Transformer.from_crs(4301, 6668, always_xy=True)   # 日本測地系 → JGD2011
KD = {c: i for i, c in enumerate('〇一二三四五六七八九')}
def k2i(s):
    if '十' in s: a, b = s.split('十'); return (KD[a] if a else 1) * 10 + (KD[b] if b else 0)
    return int(''.join(str(KD[c]) for c in s))
def norm(s):
    s = unicodedata.normalize('NFKC', str(s)).replace(' ', '').replace('ヶ', 'ケ').replace('ヵ', 'ケ')
    s = re.sub(r'^(大字|字)', '', s)
    return re.sub(r'([〇一二三四五六七八九十]+)丁目', lambda m: f'{k2i(m.group(1))}丁目', s)
T = pd.read_parquet(f'{KIT}/inputs/town_centroids_isj2024.parquet'); T['key'] = T.pref.astype(str) + '|' + T.city.map(norm) + '|' + T.town.map(norm)
T = T.drop_duplicates('key').set_index('key')
s = d.sample(min(len(d), 300000), random_state=1)
key = s.addr1_1.astype(int).astype(str) + '|' + s.addr1_2_name.map(norm) + '|' + s.addr2_name.map(norm)
ok = key.isin(T.index).values; P('町丁目名が位置参照情報と一致した割合', round(ok.mean(), 3))
def dist_m(lat1, lon1, lat2, lon2): return np.hypot((lat1 - lat2) * 110940, (lon1 - lon2) * 111320 * np.cos(np.radians(lat1)))
tl, tn = T.lat.reindex(key[ok]).values, T.lon.reindex(key[ok]).values
d_w = dist_m(s.lat_raw.values[ok], s.lon_raw.values[ok], tl, tn)
x2, y2 = tr.transform(s.lon_raw.values[ok], s.lat_raw.values[ok]); d_t = dist_m(y2, x2, tl, tn)
P('町丁目の代表点までの距離の中央値 [m]: 世界測地系と仮定', round(float(np.median(d_w))), '／日本測地系と仮定して変換', round(float(np.median(d_t))))
if np.median(d_t) < np.median(d_w) - 50: d['lon'], d['lat'] = tr.transform(d.lon_raw.values, d.lat_raw.values); P('→ 判定: 日本測地系。JGD2011に変換した')
elif np.median(d_w) < np.median(d_t) - 50: d['lon'], d['lat'] = d.lon_raw, d.lat_raw; P('→ 判定: 世界測地系。そのまま使う')
else: d['lon'], d['lat'] = d.lon_raw, d.lat_raw; P('→ 判定できず（差が50 m未満）。世界測地系として進める。この行を報告してください')
# --- 建物の一覧（第2版：建物IDがあれば建物IDでまとめ、座標は中央値にする）---
d['bkey'] = (d.lat.round(5).astype(str) + '_' + d.lon.round(5).astype(str) + '_' + d.kenchiku_date.fillna(0).astype(int).astype(str) + '_' + d.house_kaisuu.fillna(0).astype(int).astype(str))
g = d.groupby('building_id'); mlat = g.lat.transform('median'); mlon = g.lon.transform('median')
dev = dist_m(d.lat.values, d.lon.values, mlat.values, mlon.values); d['dev'] = dev
spread = d.groupby('building_id').dev.max()
P('建物IDあり', round(d.building_id.notna().mean(), 3), '／同じ建物IDの中での座標のずれ（最大値）の分位 [m] 50%,75%,90%,95%:', spread.quantile([.5, .75, .9, .95]).round(0).tolist(), '／ずれが30 mを超える建物IDの割合', round((spread > 30).mean(), 3), ' 100 m超', round((spread > 100).mean(), 3))
good = d.building_id.notna() & (d.building_id.map(spread) <= 100)
d['bkey2'] = np.where(good, 'B' + d.building_id.fillna(-1).astype('int64').astype(str), d.bkey)
d.loc[good, 'lat'] = mlat[good]; d.loc[good, 'lon'] = mlon[good]
d['bid'] = pd.factorize(d.bkey2)[0]
B = d.groupby('bid').agg(lon=('lon', 'median'), lat=('lat', 'median'), n_ads=('lon', 'size')).reset_index()
P('建物', len(B), '（建物IDでまとめたもの', int(d[good].bid.nunique()), '）／unit_id の種類', d.unit_id.nunique())
P('向き（window_angle）が入っている割合', round(d.window_angle.between(1, 8).mean(), 3), '／所在階が入っている割合', round(d.room_kaisuu.notna().mean(), 3))
d.drop(columns=['bkey', 'bkey2', 'dev', 'nl', 'el', 'lat_raw', 'lon_raw']).to_parquet(f'{W}/ads.parquet', index=False); B.to_parquet(f'{W}/buildings.parquet', index=False)
P('完了: ads.parquet', len(d), '行, buildings.parquet', len(B), '行')
