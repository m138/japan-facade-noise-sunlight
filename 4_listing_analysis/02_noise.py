# Step 2: nighttime road traffic noise without screening at the location of each listed building (nationwide model), and the direction of the nearest census road.
"""Step 2. 建物の座標に、2015年・2021年の夜間道路交通騒音 Lnight（全国モデル https://github.com/m138/japan-night-road-noise の v4）と、最寄りのセンサス道路の方向を付ける。
使い方: python 02_noise.py <作業フォルダ>
出力: buildings_noise.parquet, log_02.txt"""
import pandas as pd, numpy as np, shapely, sys, os, geopandas as gpd, pyproj, time
HERE = os.path.dirname(os.path.abspath(__file__)); KIT = os.path.dirname(HERE); sys.path.insert(0, HERE); import noise_lib as nl
W = sys.argv[1]; S = f'{KIT}/inputs'; H = 4.0; CUT = 200.0
REG = {**{p: '北海道・東北' for p in ['01', '02', '03', '04', '05', '06', '07']}, **{p: '関東' for p in ['08', '09', '10', '11', '12', '13', '14']}, **{p: '中部' for p in ['15', '16', '17', '18', '19', '20', '21', '22', '23']},
       **{p: '近畿' for p in ['24', '25', '26', '27', '28', '29', '30']}, **{p: '中国・四国' for p in ['31', '32', '33', '34', '35', '36', '37', '38', '39']}, **{p: '九州・沖縄' for p in ['40', '41', '42', '43', '44', '45', '46', '47']}}
V = pd.read_csv(f'{S}/national_validation_points.csv', dtype={'pref': str})
bias_gen = V[V.grp == 'gen'].groupby(V.pref.map(REG)).err.mean().to_dict(); V['rtc'] = V.rt.astype(str).str[0].where(V.rt.astype(str).str[0].isin(['1', '2']), 'other')
bias_mw = V[V.grp == 'mw'].groupby('rtc').err.mean().to_dict()
prof = nl.night_profile(f'{S}/census27.csv')
P = pd.read_parquet(f'{W}/buildings.parquet'); out = P[['bid']].copy(); zone = np.array([nl.utm_epsg(x) for x in P.lon]); t0 = time.time()
for NET in ('2021', '2015'):
    G = gpd.read_parquet(f'{S}/geo/traffic_census_{NET}_converted.parquet'); n = lambda c: pd.to_numeric(G[c], errors='coerce')
    K = pd.DataFrame({'id': G.census.astype(str), 'rt': G['道路種別'].astype(str).str.strip(), 'muni': G['市区町村コード'].astype(str).str.zfill(5),
        'motorway': G['自動車専用道路の別'].astype(str).str.strip(), 'oneway': G['一方通行フラグ'].astype(str).str.strip(),
        'u12s': n('昼間１２時間自動車類交通量（上下合計）／小型車（台）'), 'u12l': n('昼間１２時間自動車類交通量（上下合計）／大型車（台）'),
        'u24s': n('２４時間自動車類交通量（上下合計）／小型車（台）'), 'u24l': n('２４時間自動車類交通量（上下合計）／大型車（台）'),
        'd12s': np.nan, 'd12l': np.nan, 'd24s': np.nan, 'd24l': np.nan,
        'roadw': n('幅員構成／道路部幅員（ｍ）'), 'carw': n('幅員構成／車道部幅員（ｍ）'), 'medw': n('幅員構成／中央帯幅員（ｍ）'), 'vlim': n('指定最高速度（ｋｍ／ｈ）')})
    K = gpd.GeoDataFrame(K, geometry=G.geometry.values, crs=G.crs)
    SRC = nl.source_table(K.drop_duplicates('id'), prof).set_index('id')
    K = K[K.id.isin(SRC.index[SRC.ok])].dissolve(by='id').reset_index(); K['pref'] = K.muni.str[:2]
    rtc = K.rt.astype(str).str[0].where(K.rt.astype(str).str[0].isin(['1', '2']), 'other'); grp = SRC.loc[K.id, 'grp'].values
    b = np.where(grp == 'mw', rtc.map(bias_mw).values, K.pref.map(REG).map(bias_gen).fillna(np.mean(list(bias_gen.values()))).values)
    K['S'] = SRC.loc[K.id, 'S'].values * 10 ** (-b / 10); K['off'] = SRC.loc[K.id, 'off'].values; K['mw'] = (grp == 'mw'); K['v24'] = (K.u24s.fillna(0) + K.u24l.fillna(0)).values
    K['geometry'] = K.geometry.simplify(0.00002)
    Ln = np.full(len(P), np.nan); dmin = np.full(len(P), np.nan); az = np.full(len(P), np.nan); vnear = np.full(len(P), np.nan); mwnear = np.full(len(P), np.nan)
    for z in np.unique(zone):
        m = np.where(zone == z)[0]; tr = pyproj.Transformer.from_crs(4326, int(z), always_xy=True); px, py = tr.transform(P.lon.values[m], P.lat.values[m])
        Kz = K.to_crs(int(z)); Kz = Kz[Kz.intersects(shapely.box(px.min(), py.min(), px.max(), py.max()).buffer(3000))]
        if len(Kz) == 0: continue
        pts = shapely.points(px, py); rtree = shapely.STRtree(pts); SG = nl.segments(Kz.geometry.values, Kz.id.values); src = Kz.set_index('id'); E = np.zeros(len(pts))
        Sv = src.S.reindex(SG.id.values).values; Ov = src.off.reindex(SG.id.values).values
        for i0 in range(0, len(SG), 5000):
            sg = SG.iloc[i0:i0 + 5000]; lines = shapely.linestrings(np.stack([np.c_[sg.ax, sg.ay], np.c_[sg.bx, sg.by]], axis=1))
            si, ri = rtree.query(lines, predicate='dwithin', distance=CUT)
            if len(si) == 0: continue
            np.add.at(E, ri, nl.seg_energy(sg.ax.values[si], sg.ay.values[si], sg.bx.values[si], sg.by.values[si], px[ri], py[ri], Sv[i0 + si], Ov[i0 + si], H))
        Ln[m] = np.where(E > 0, 10 * np.log10(np.maximum(E, 1e-30)), np.nan)
        g = Kz.geometry.values; t = shapely.STRtree(g); j, dd = t.query_nearest(pts, max_distance=3000, return_distance=True, all_matches=False)
        dmin[m[j[0]]] = dd; vnear[m[j[0]]] = Kz.v24.values[j[1]]; mwnear[m[j[0]]] = Kz.mw.values[j[1]]
        sl = shapely.get_coordinates(shapely.shortest_line(pts[j[0]], g[j[1]])).reshape(-1, 2, 2)
        az[m[j[0]]] = (np.degrees(np.arctan2(sl[:, 1, 0] - sl[:, 0, 0], sl[:, 1, 1] - sl[:, 0, 1])) + 360) % 360   # 建物から最寄り道路への方位（北=0、時計回り）
        print(NET, 'zone', z, len(m), 'points', round(time.time() - t0), 's', flush=True)
    out[f'L{NET[2:]}'] = np.clip(np.nan_to_num(Ln, nan=40.0), 40, None); out[f'dist{NET[2:]}'] = dmin; out[f'az{NET[2:]}'] = az; out[f'v24_{NET[2:]}'] = vnear; out[f'mw{NET[2:]}'] = mwnear
out.to_parquet(f'{W}/buildings_noise.parquet', index=False)
with open(f'{W}/log_02.txt', 'w', encoding='utf-8') as f:
    q = out.L21.quantile([.05, .25, .5, .75, .95]).round(1).tolist()
    s = f"建物 {len(out)}\nLnight2021 の分位（5,25,50,75,95%）{q}\n40 dB（センサス道路の影響なし）の割合 {round((out.L21<=40).mean(),3)}\n55 dB以上 {round((out.L21>=55).mean(),3)} 60 dB以上 {round((out.L21>=60).mean(),3)} 65 dB以上 {round((out.L21>=65).mean(),3)}\n|L21-L15|>=1 dB の建物 {int(((out.L21-out.L15).abs()>=1).sum())} >=3 dB {int(((out.L21-out.L15).abs()>=3).sum())}\n"
    f.write(s); print(s)
