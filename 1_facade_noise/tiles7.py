# Split one of the five other cities into tiles of about 2.7 km and run shieldH7.py on each tile. Resumable.
# 5都市：全建物を約2.7 kmのタイルに分け（周囲約350 mの建物を遮蔽物として含める）、shieldH7.py を実行。再開可能。
# usage: tiles7.py city part nparts [only_tile_i only_tile_j]
import sys, os, subprocess, numpy as np, pandas as pd, shapely
C=sys.argv[1]; PREP=sys.argv[2]=='prep'; part,n=(0,1) if PREP else (int(sys.argv[2]),int(sys.argv[3])); B='work/'+C; D=B+'/tiles'; os.makedirs(D,exist_ok=True); os.makedirs(B+'/tH',exist_ok=True)
A=B+'/all_bldg.parquet'
if not os.path.exists(A):
    d=pd.read_parquet(f'data/bldg_{C}/{C}_bldg.parquet',columns=['gid','height','storeys','wkb']).drop_duplicates('gid')
    c=shapely.centroid(shapely.from_wkb(d.wkb.values)); d['clon']=shapely.get_x(c); d['clat']=shapely.get_y(c); d.to_parquet(A+'.tmp'); os.replace(A+'.tmp',A)
if PREP: sys.exit(0)
d=pd.read_parquet(A); DX,DY,BX,BY=0.03,0.025,0.004,0.0032
ix=np.floor(d.clon/DX).astype(int); iy=np.floor(d.clat/DY).astype(int); tiles=sorted(set(zip(ix,iy)))
if len(sys.argv)>5: tiles=[(int(sys.argv[4]),int(sys.argv[5]))]
cnt=pd.Series(list(zip(ix,iy))).value_counts()
tiles=sorted(tiles,key=lambda t:-cnt.get(t,0))   # 大きいタイルから
for k,(i,j) in enumerate(tiles):
    if k%n!=part: continue
    out=f'{D}/t_{i}_{j}_bldgH.parquet'
    if os.path.exists(out): continue
    x0,x1,y0,y1=i*DX,(i+1)*DX,j*DY,(j+1)*DY
    s=d[(d.clon>=x0-BX)&(d.clon<x1+BX)&(d.clat>=y0-BY)&(d.clat<y1+BY)]; inp=f'{B}/tH/in_{i}_{j}.parquet'; s[['gid','height','storeys','wkb']].to_parquet(inp)
    r=subprocess.run([sys.executable,os.path.join(os.path.dirname(os.path.abspath(__file__)),'shieldH7.py'),C,inp,f'{B}/tH/o_{i}_{j}',str(x0),str(x1),str(y0),str(y1)],stdout=open(f'{B}/tH/log_{i}_{j}.txt','w'),stderr=subprocess.STDOUT)
    if r.returncode==0: os.replace(f'{B}/tH/o_{i}_{j}_bldgH.parquet',out); print('tile',i,j,len(s),'ok',flush=True)
    else: print('tile',i,j,'FAILED',flush=True)
    os.remove(inp)
