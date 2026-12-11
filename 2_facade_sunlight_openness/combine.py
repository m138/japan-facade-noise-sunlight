# Join the building tables written by getcity.py into one table per city (buildings without a height or lower than 2 m are dropped).
# メッシュ別 parquet -> 都市の建物表（gid, lon, lat, height, storeys, wkb）。高さ2 m未満・欠測は除く
import sys, glob, pandas as pd, numpy as np, shapely
code, out = sys.argv[1], sys.argv[2]
T = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f'work/plateau/{code}/pq/*.parquet'))], ignore_index=True).drop_duplicates('gid')
n0 = len(T); T = T[T.height.notna() & (T.height >= 2)].reset_index(drop=True)
g = shapely.from_wkb(T.wkb.values); c = shapely.point_on_surface(g); T['lon'] = shapely.get_x(c); T['lat'] = shapely.get_y(c)
T[['gid', 'lon', 'lat', 'height', 'storeys', 'wkb']].to_parquet(out); print(code, n0, '->', len(T), 'lat', round(T.lat.mean(), 3), 'lon', round(T.lon.mean(), 3))
