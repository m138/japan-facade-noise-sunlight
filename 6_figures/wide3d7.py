# City-wide 3D view of all buildings of one city, with façades colored by estimated nighttime noise or winter-solstice sunlight.
# 広域の3次元図：PLATEAUの全建物を斜め上から見て、外壁面ごとの夜間騒音・冬至の日照で色分け
# 7都市版（wide3d.py に札幌・仙台・名古屋・広島・福岡を追加）
# 使い方: python wide3d7.py tokyo|osaka|sapporo|sendai|nagoya|hiroshima|fukuoka noise|sun 出力png [仰角 方位回転 高さ倍率 dpi 幅mm]
import warnings; warnings.filterwarnings('ignore')
import sys, time, numpy as np, pandas as pd, pyarrow.parquet as pq, shapely, matplotlib as mpl
mpl.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import BoundaryNorm, ListedColormap, to_rgba_array
city,var,out=sys.argv[1],sys.argv[2],sys.argv[3]
EL=float(sys.argv[4]) if len(sys.argv)>4 else 40; ROT=float(sys.argv[5]) if len(sys.argv)>5 else 0
VE=float(sys.argv[6]) if len(sys.argv)>6 else 3; DPI=int(sys.argv[7]) if len(sys.argv)>7 else 300; WMM=float(sys.argv[8]) if len(sys.argv)>8 else 180
G='data/plateau/'; J='data/'
pre={'tokyo':'tokyo23'}.get(city,city)
import os
HD=os.environ.get('W3D_H','data/plateauH/')  # 5都市の bldgH（5都市の騒音の表を置いた場所）
BF=G+f'{pre}_bldg.parquet' if city in ('tokyo','osaka') else J+f'bldg_{city}/{city}_bldg.parquet'
HF=G+f'{pre}_bldgH.parquet' if city in ('tokyo','osaka') else HD+f'{city}_bldgH.parquet'
t0=time.time()
b=pq.read_table(BF,columns=['gid','lon','lat','height','wkb']).to_pandas().dropna(subset=['wkb','height'])
J_=1  # 4 m の高さ
if var=='noise':
    cols=[f'L1_dir{k}_h{J_}' for k in range(1,9)]; v=pq.read_table(HF,columns=['gid']+cols).to_pandas()
    cl=['#f2f0e6','#fee8a0','#fdc46b','#f58b4c','#d9442f','#8f1023']; bd=[-1e9,45,50,55,60,65,1e9]
else:
    cols=[f'sun_d{k}_h{J_}' for k in range(1,9)]; v=pq.read_table(J+f'sunJ/{pre}_sunJ.parquet',columns=['gid']+cols).to_pandas()
    cl=['#3b4a5a','#5d7a8c','#8fb0b8','#cfdcc0','#f4e7a1','#f6c945','#e89a12']; bd=[-1e9,0.001,1,2,3,4,5,1e9]
import geopandas as gpd
_g=gpd.read_file('data/admin/municipalities_v4.gpkg')
_c=_g.municipality_code.astype(str).str.zfill(5)
RG={'tokyo':('13101','13123'),'osaka':('27102','27128'),'sapporo':('01101','01110'),'sendai':('04101','04105'),'nagoya':('23101','23116'),'hiroshima':('34101','34108'),'fukuoka':('40131','40137')}[city]
_m=_c.between(*RG)
_u=shapely.union_all(_g[_m].geometry.values); shapely.prepare(_u)
b=b[shapely.contains_xy(_u,b.lon.values,b.lat.values)]
b=b.merge(v,on='gid',how='left').reset_index(drop=True)
A=b[cols].to_numpy(float).copy()
# 値のない方位は両隣の平均（騒音はエネルギー平均）
for k in range(8):
    m=~np.isfinite(A[:,k]); l=A[:,(k-1)%8]; r=A[:,(k+1)%8]
    if var=='noise': f=10*np.log10(np.nanmean(np.c_[10**(l/10),10**(r/10)],1))
    else: f=np.nanmean(np.c_[l,r],1)
    A[m,k]=f[m]
roofv=np.nanmax(A,1) if var=='noise' else A[:,4]   # 騒音は最も大きい面、日照は南面
cm=ListedColormap(cl); nm=BoundaryNorm(bd,cm.N); rgba=np.asarray(cm.colors and [mpl.colors.to_rgba(c) for c in cl])
def col(x):
    i=np.clip(np.searchsorted(bd,x,side='right')-1,0,len(cl)-1); c=rgba[i].copy(); c[~np.isfinite(x)]=mpl.colors.to_rgba('#d8d8d8'); return c
print('read',len(b),round(time.time()-t0,1),flush=True)
P=shapely.from_wkb(b.wkb.values)
# 多角形の最大の部分、0.5 mで単純化（経緯度のままなので度に換算）
cx,cy=b.lon.mean(),b.lat.mean(); kx=111320*np.cos(np.radians(cy)); ky=110940
P=shapely.transform(P,lambda c:np.c_[(c[:,0]-cx)*kx,(c[:,1]-cy)*ky])
parts=shapely.get_parts(P,return_index=True); ar=shapely.area(parts[0])
dfp=pd.DataFrame({'i':parts[1],'a':ar}); best=dfp.sort_values('a').groupby('i').tail(1).sort_values('i')
P2=np.full(len(b),None,object); P2[best.i.values]=parts[0][best.index.values]
P2=shapely.simplify(P2,0.5); P2=shapely.orient_polygons(P2) if hasattr(shapely,'orient_polygons') else np.array([shapely.geometry.polygon.orient(p,1.0) for p in P2],object)
ok=~shapely.is_empty(P2); 
# 回転（ROT度：視点を南から西へ回す）
th=np.radians(ROT); R=np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]])
ext=shapely.get_exterior_ring(P2)
C,idx=shapely.get_coordinates(ext,return_index=True)
H=np.maximum(b.height.to_numpy(float),3.0)
se,ce=np.sin(np.radians(EL)),np.cos(np.radians(EL))
Cr=C@R.T
# 辺
same=idx[1:]==idx[:-1]
e0=np.where(same)[0]; x1,y1=C[e0,0],C[e0,1]; x2,y2=C[e0+1,0],C[e0+1,1]; bi=idx[e0]
nx,ny=(y2-y1),-(x2-x1)   # CCWの外向き法線
L=np.hypot(nx,ny); keep=L>0.3
brg=(np.degrees(np.arctan2(nx,ny))%360); kk=np.round(brg/45).astype(int)%8
# 見える面：回転後の法線が手前（-y'）向き
nyr=np.sin(th)*nx+np.cos(th)*ny
vis=keep&(nyr<0)
e0,bi,kk=e0[vis],bi[vis],kk[vis]
X1,Y1=Cr[e0,0],Cr[e0,1]; X2,Y2=Cr[e0+1,0],Cr[e0+1,1]; hh=H[bi]*ce*VE
W=np.stack([np.c_[X1,Y1*se],np.c_[X2,Y2*se],np.c_[X2,Y2*se+hh],np.c_[X1,Y1*se+hh]],1)
wv=A[bi,kk]; wc=col(wv); wc[:,:3]*=0.82   # 外壁は少し暗く
# 屋根
rc=col(roofv)
order=np.argsort(-(np.bincount(idx,weights=Cr[:,1],minlength=len(b))/np.maximum(np.bincount(idx,minlength=len(b)),1)))
order=order[ok[order]]
print('edges',len(e0),'bldgs',len(order),round(time.time()-t0,1),flush=True)
# 描く順：遠い建物から、各建物は外壁→屋根
starts=np.r_[0,np.cumsum(np.bincount(idx,minlength=len(b)))]
Ys=Cr[:,1]*se+np.repeat(H*ce*VE,np.bincount(idx,minlength=len(b)))
wb=np.bincount(bi,minlength=len(b)); ws=np.r_[0,np.cumsum(wb)]
wo=np.argsort(bi,kind='stable'); W=W[wo]; wc=wc[wo]
allx=Cr[:,0]; ally=Ys
x0,x1_=allx.min(),allx.max(); y0,y1_=ally.min(),ally.max()
wi=WMM/25.4; hi=wi*(y1_-y0)/(x1_-x0)
from PIL import Image
NCH=int(np.ceil(len(order)/200000)); base=None
for c_ in range(NCH):
    polys=[]; cols_=[]
    for i in order[c_*200000:(c_+1)*200000]:
        a,z=ws[i],ws[i+1]
        if z>a: polys.extend(W[a:z]); cols_.extend(wc[a:z])
        s,e=starts[i],starts[i+1]; polys.append(np.c_[Cr[s:e,0],Ys[s:e]]); cols_.append(rc[i])
    fig=plt.figure(figsize=(wi,hi)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(x0,x1_); ax.set_ylim(y0,y1_); ax.set_aspect('equal'); ax.axis('off')
    ax.add_collection(PolyCollection(polys,facecolors=cols_,edgecolors='none',linewidths=0,antialiaseds=False))
    fig.canvas.draw(); im=Image.frombuffer('RGBA',fig.canvas.get_width_height(),fig.canvas.buffer_rgba()).copy() if False else None
    fig.savefig(out+f'.part{c_}.png',dpi=DPI,transparent=True); plt.close(fig); del polys,cols_
    im=Image.open(out+f'.part{c_}.png').convert('RGBA')
    base=im if base is None else Image.alpha_composite(base,im)
    print('chunk',c_,NCH,round(time.time()-t0,1),flush=True)
bg=Image.new('RGBA',base.size,(255,255,255,255)); Image.alpha_composite(bg,base).convert('RGB').save(out,dpi=(DPI,DPI))
import os,glob
for f_ in glob.glob(out+'.part*.png'): os.remove(f_)
print('done',round(time.time()-t0,1),'size in',round(wi,2),round(hi,2),flush=True)
np.save(out.replace('.png','_ext.npy'),np.array([x0,x1_,y0,y1_,cx,cy,kx,ky,EL,ROT,VE]))
