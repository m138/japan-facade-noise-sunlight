# Split Osaka City into tiles of about 2.7 km and run shield3_osaka.py (façade noise at 4 m) on each tile. Resumable.
# 大阪市：全建物をまとめ、約2.7 kmのタイルごとに（周囲約350 mの建物を遮蔽物として含めて）shield3_osaka.py を実行。再開可能。
# usage: osaka_tiles.py part nparts
import sys, os, glob, subprocess, numpy as np, pandas as pd, shapely
B='work/plateau'; D='data/plateau/osaka/tiles'; os.makedirs(D,exist_ok=True); os.makedirs(B+'/osaka/t',exist_ok=True)
A=B+'/osaka/all_bldg.parquet'
if not os.path.exists(A):
    d=pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(B+'/osaka/pq/*.parquet'))],ignore_index=True).drop_duplicates('gid')
    c=shapely.centroid(shapely.from_wkb(d.wkb.values)); d['clon']=shapely.get_x(c); d['clat']=shapely.get_y(c); d.to_parquet(A+'.tmp'); os.replace(A+'.tmp',A)
d=pd.read_parquet(A); DX,DY,BX,BY=0.03,0.025,0.004,0.0032
ix=np.floor(d.clon/DX).astype(int); iy=np.floor(d.clat/DY).astype(int); tiles=sorted(set(zip(ix,iy)))
part,n=int(sys.argv[1]),int(sys.argv[2])
for k,(i,j) in enumerate(tiles):
    if k%n!=part: continue
    out=f'{D}/t_{i}_{j}_bldg.parquet'
    if os.path.exists(out): continue
    x0,x1,y0,y1=i*DX,(i+1)*DX,j*DY,(j+1)*DY
    s=d[(d.clon>=x0-BX)&(d.clon<x1+BX)&(d.clat>=y0-BY)&(d.clat<y1+BY)]; inp=f'{B}/osaka/t/in_{i}_{j}.parquet'; s[['gid','height','storeys','usage','wkb']].to_parquet(inp)
    r=subprocess.run([sys.executable,os.path.join(os.path.dirname(os.path.abspath(__file__)),'shield3_osaka.py'),inp,f'{B}/osaka/t/o_{i}_{j}',str(x0),str(x1),str(y0),str(y1)],stdout=open(f'{B}/osaka/t/log_{i}_{j}.txt','w'),stderr=subprocess.STDOUT)
    if r.returncode==0: os.replace(f'{B}/osaka/t/o_{i}_{j}_bldg.parquet',out) if False else subprocess.run(['cp',f'{B}/osaka/t/o_{i}_{j}_bldg.parquet',out]); print('tile',i,j,len(s),'ok',flush=True)
    else: print('tile',i,j,'FAILED',flush=True)
    os.remove(inp)
