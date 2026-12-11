# Tunnel sections, step 1: list the row groups of the Overture Maps transportation segments (release 2026-11-18.0) that overlap the five cities (writes rg.csv).
import pyarrow.fs as fs, pyarrow.parquet as pq, pyarrow as pa, os, time, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
s=fs.S3FileSystem(anonymous=True,region='us-west-2',proxy_options=os.environ.get('HTTPS_PROXY'))
P='overturemaps-us-west-2/release/2026-11-18.0/theme=transportation/type=segment/'
fi=[f.path for f in s.get_file_info(fs.FileSelector(P)) if f.path.endswith('.parquet')]
B={'sapporo':(141.15,42.85,141.55,43.20),'sendai':(140.55,38.10,141.05,38.45),'nagoya':(136.78,35.02,137.07,35.27),'hiroshima':(132.15,34.25,132.70,34.65),'fukuoka':(130.20,33.45,130.55,33.70)}
X0=min(b[0] for b in B.values());X1=max(b[2] for b in B.values());Y0=min(b[1] for b in B.values());Y1=max(b[3] for b in B.values())
def scan(p):
    for k in range(4):
        try:
            f=pq.ParquetFile(s.open_input_file(p)); md=f.metadata; names=[md.schema.column(i).path for i in range(md.num_columns)]
            ix={n:names.index(n) for n in ['bbox.xmin','bbox.xmax','bbox.ymin','bbox.ymax']}; out=[]
            for r in range(md.num_row_groups):
                rg=md.row_group(r); st={n:rg.column(i).statistics for n,i in ix.items()}
                xmin=st['bbox.xmin'].min; xmax=st['bbox.xmax'].max; ymin=st['bbox.ymin'].min; ymax=st['bbox.ymax'].max
                for c,(a0,b0,a1,b1) in B.items():
                    if xmin<a1 and xmax>a0 and ymin<b1 and ymax>b0: out.append((p,r)); break
            return out
        except Exception as e: err=e; time.sleep(3)
    print('fail',p,err,flush=True); return []
t=time.time()
with ThreadPoolExecutor(8) as ex: R=sum(ex.map(scan,fi),[])
print('row groups',len(R),'files',len(set(p for p,_ in R)),round(time.time()-t),'s',flush=True)
pd.DataFrame(R,columns=['p','r']).to_csv('rg.csv',index=False)
