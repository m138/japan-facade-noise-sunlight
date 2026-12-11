# Tunnel sections, step 2: read the road segments of the five cities from Overture Maps and mark tunnel and bridge sections (writes roads5.parquet; the rows with a tunnel flag are in tunnels7.parquet).
import pyarrow.fs as fs, pyarrow.parquet as pq, pyarrow as pa, os, time, numpy as np, pandas as pd, shapely
from concurrent.futures import ThreadPoolExecutor
s=fs.S3FileSystem(anonymous=True,region='us-west-2',proxy_options=os.environ.get('HTTPS_PROXY'))
R=pd.read_csv('rg.csv')
B={'sapporo':(141.15,42.85,141.55,43.20),'sendai':(140.55,38.10,141.05,38.45),'nagoya':(136.78,35.02,137.07,35.27),'hiroshima':(132.15,34.25,132.70,34.65),'fukuoka':(130.20,33.45,130.55,33.70)}
def rd(a):
    p,r=a
    for k in range(4):
        try:
            f=pq.ParquetFile(s.open_input_file(p)); t=f.read_row_group(int(r),columns=['id','subtype','class','subclass','road_flags','geometry','bbox','names']).to_pandas()
            t=t[(t.subtype=='road')&t['class'].isin(['motorway','trunk','primary','secondary','tertiary'])]
            b=pd.json_normalize(t.bbox.tolist()); t['x0'],t['x1'],t['y0'],t['y1']=b.xmin.values,b.xmax.values,b.ymin.values,b.ymax.values
            m=np.zeros(len(t),bool); t['city']=''
            for c,(a0,b0,a1,b1) in B.items():
                mm=(t.x0<a1)&(t.x1>a0)&(t.y0<b1)&(t.y1>b0); t.loc[mm,'city']=c; m|=mm.values
            t=t[m].copy()
            def fr(v,key):
                if v is None or len(v)==0: return 0.0
                tot=0.0
                for x in v:
                    vals=x.get('values'); vals=[] if vals is None else list(vals)
                    if key in vals:
                        b=x.get('between'); b=[0.0,1.0] if b is None else list(b); tot+=float(b[1])-float(b[0])
                return min(tot,1.0)
            t['frac_t']=t.road_flags.map(lambda v: fr(v,'is_tunnel')); t['frac_b']=t.road_flags.map(lambda v: fr(v,'is_bridge'))
            t['tunnel']=t.frac_t>0; t['bridge']=t.frac_b>0
            def tsub(v,g):
                if v is None or len(v)==0: return None
                from shapely.ops import substring
                L=shapely.from_wkb(g); parts=[]
                for x in v:
                    vals=x.get('values'); vals=[] if vals is None else list(vals)
                    if 'is_tunnel' in vals:
                        b=x.get('between'); b=[0.0,1.0] if b is None else list(b)
                        try: parts.append(substring(L,float(b[0]),float(b[1]),normalized=True))
                        except Exception: pass
                if not parts: return None
                return shapely.to_wkb(shapely.union_all(parts))
            t['tgeom']=[tsub(v,g) for v,g in zip(t.road_flags,t.geometry)]
            t['name']=t.names.map(lambda d: d.get('primary') if isinstance(d,dict) else None)
            return t[['id','city','class','subclass','name','tunnel','bridge','frac_t','frac_b','geometry','tgeom']]
        except Exception as e: err=e; time.sleep(3)
    print('fail',p,r,err,flush=True); return pd.DataFrame()
t0=time.time()
with ThreadPoolExecutor(6) as ex: D=pd.concat(list(ex.map(rd,R.itertuples(index=False,name=None))),ignore_index=True)
D.to_parquet('roads5.parquet'); print(len(D),round(time.time()-t0),'s'); print(D.groupby('city').agg(n=('id','size'),tun=('tunnel','sum')))
print(D[D.tunnel].groupby(['city','class']).size())
