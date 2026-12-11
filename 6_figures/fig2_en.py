# Block-level 3D view: façade noise on the left and winter-solstice sunlight on the right, at the height of each floor.
# 図2（英語版）：同じ街区を同じ視点から、左に外壁面の夜間騒音、右に冬至の日照時間（階に応じた高さの値）
# 使い方: python fig2_en.py 中心経度 中心緯度 [方位角 仰角] [出力（拡張子なし）]
import sys, pandas as pd, numpy as np, pyarrow.dataset as ds, shapely, geopandas as gpd, matplotlib as mpl, matplotlib.pyplot as plt
from shapely.geometry.polygon import orient
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from matplotlib.colors import BoundaryNorm, ListedColormap
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'axes.unicode_minus':False})
B0='data/plateau/tokyo23_bldg.parquet'
BH='data/plateau/tokyo23_bldgH.parquet'
BS='data/sunJ/tokyo23_sunJ.parquet'
ROAD='inputs/geo/traffic_census_2021_converted.parquet'
CX,CY=float(sys.argv[1]),float(sys.argv[2]); AZ=float(sys.argv[3]) if len(sys.argv)>3 else -70; EL=float(sys.argv[4]) if len(sys.argv)>4 else 30
OUT=sys.argv[5] if len(sys.argv)>5 else 'fig1'
W,H=300,220; kx=111320*np.cos(np.radians(CY)); ky=110940
X0,X1=CX-W/2/kx,CX+W/2/kx; Y0,Y1=CY-H/2/ky,CY+H/2/ky
f=ds.field; flt=(f('lon')>X0-0.0004)&(f('lon')<X1+0.0004)&(f('lat')>Y0-0.0004)&(f('lat')<Y1+0.0004)
d=ds.dataset(B0).to_table(columns=['gid','lon','lat','height','wkb'],filter=flt).to_pandas().dropna(subset=['wkb','height'])
hc=['gid']+[f'L1_dir{k}_h{j}' for k in range(1,9) for j in range(9)]
sc=['gid']+[f'sun_d{k}_h{j}' for k in range(1,9) for j in range(9)]
gids=set(d.gid)
dh=ds.dataset(BH).to_table(columns=hc,filter=f('gid').isin(list(gids))).to_pandas()
dsn=ds.dataset(BS).to_table(columns=sc,filter=f('gid').isin(list(gids))).to_pandas()
d=d.merge(dh,on='gid',how='left').merge(dsn,on='gid',how='left').reset_index(drop=True)
def poly(w):
    p=shapely.from_wkb(w); p=max(p.geoms,key=lambda q:q.area) if p.geom_type!='Polygon' else p; return orient(p,1.0)
P=[poly(w) for w in d.wkb.values]
co=[np.c_[(np.asarray(p.exterior.coords)[:,0]-CX)*kx+W/2,(np.asarray(p.exterior.coords)[:,1]-CY)*ky+H/2] for p in P]
cen=np.array([c[:-1].mean(0) for c in co]); sel=np.where((cen[:,0]>=0)&(cen[:,0]<W)&(cen[:,1]>=0)&(cen[:,1]<H))[0]
# 色
ncl=['#f2f0e6','#fee8a0','#fdc46b','#f58b4c','#d9442f','#8f1023']; nb=[40,45,50,55,60,65,200]; ncm=ListedColormap(ncl); nnm=BoundaryNorm(nb,ncm.N)
nlab=['<45','45–50','50–55','55–60','60–65','≥65']
scl=['#3b4a5a','#5d7a8c','#8fb0b8','#cfdcc0','#f4e7a1','#f6c945','#e89a12']; sb=[-1,0.001,1,2,3,4,5,99]; scm=ListedColormap(scl); snm=BoundaryNorm(sb,scm.N)
slab=['0','0–1','1–2','2–3','3–4','4–5','≥5']
HE=[0,2.75,5.75,9,12,15.75,21.75,30.75,43,999]   # 9通りの高さ（1.5〜50 m）の境界
def val(r,key,k,j):
    v=r[f'{key}{k+1}_h{j}'] if f'{key}{k+1}_h{j}' in r else np.nan
    jj=j
    while not np.isfinite(v) and jj>0: jj-=1; v=r[f'{key}{k+1}_h{jj}']
    if not np.isfinite(v):
        a=[]
        for kk in ((k-1)%8,(k+1)%8):
            u=r[f'{key}{kk+1}_h{j}']; jj=j
            while not np.isfinite(u) and jj>0: jj-=1; u=r[f'{key}{kk+1}_h{jj}']
            if np.isfinite(u): a.append(u)
        if a: v=10*np.log10(np.mean(10**(np.array(a)/10))) if key=='L1_dir' else float(np.mean(a))
    return v
def build(key,cm,nm,fill):
    walls=[]; wc=[]; roofs=[]
    for i in sel:
        r=d.iloc[i]; xs_=co[i][:,0]; ys_=co[i][:,1]; h=float(max(r.height,3))
        for q in range(len(xs_)-1):
            dx=xs_[q+1]-xs_[q]; dy=ys_[q+1]-ys_[q]
            if np.hypot(dx,dy)<0.3: continue
            k=int(np.round((np.degrees(np.arctan2(dy,-dx))%360)/45))%8   # 外向き法線の方位（北=0、時計回り）
            for j in range(9):
                z0,z1=HE[j],min(HE[j+1],h)
                if z0>=h: break
                v=val(r,key,k,j)
                walls.append([(xs_[q],ys_[q],z0),(xs_[q+1],ys_[q+1],z0),(xs_[q+1],ys_[q+1],z1),(xs_[q],ys_[q],z1)])
                wc.append(cm(nm(v)) if np.isfinite(v) else fill)
        roofs.append([(a_,b_,h) for a_,b_ in zip(xs_,ys_)])
    return walls,wc,roofs
R=gpd.read_parquet(ROAD,columns=['geometry','２４時間自動車類交通量（上下合計）／合計（台）','幅員構成／道路部幅員（ｍ）'])
R=R[R.intersects(shapely.box(X0,Y0,X1,Y1))&(R['２４時間自動車類交通量（上下合計）／合計（台）']>=20000)]
box=shapely.box(0,0,W,H); rp=[]; rl=[]
for g_,wd in zip(R.geometry,pd.to_numeric(R['幅員構成／道路部幅員（ｍ）'],errors='coerce').fillna(20)):
    for ln in (g_.geoms if g_.geom_type.startswith('Multi') else [g_]):
        c=np.asarray(ln.coords); L=shapely.LineString(np.c_[(c[:,0]-CX)*kx+W/2,(c[:,1]-CY)*ky+H/2]); rl.append(L)
        g2=L.buffer(float(wd)/2,cap_style='flat').intersection(box)
        for p in ([] if g2.is_empty else (g2.geoms if g2.geom_type.startswith('Multi') else [g2])): rp.append([(x,y,0.05) for x,y in p.exterior.coords])
print('建物',len(sel),'道路',len(R),R['２４時間自動車類交通量（上下合計）／合計（台）'].tolist())
# 道路側の注目する外壁面：A＝南向きで騒音65 dB以上・日照4時間以上、B＝北向きで騒音65 dB以上・日照0.5時間未満（道路に近いもの）
def pick(kdir,cond,hmin):
    best=None
    for i in sel:
        r=d.iloc[i]; h=float(r.height)
        if h<hmin: continue
        j=4 if h>15.75 else (3 if h>12 else 2)
        if not cond(val(r,'L1_dir',kdir,j),val(r,'sun_d',kdir,j)): continue
        xs_=co[i][:,0]; ys_=co[i][:,1]; bq=None
        for q in range(len(xs_)-1):
            dx=xs_[q+1]-xs_[q]; dy=ys_[q+1]-ys_[q]; L_=np.hypot(dx,dy)
            if int(np.round((np.degrees(np.arctan2(dy,-dx))%360)/45))%8==kdir and (bq is None or L_>bq[0]): bq=(L_,q)
        if bq:
            q_=bq[1]; m_=shapely.Point((xs_[q_]+xs_[q_+1])/2,(ys_[q_]+ys_[q_+1])/2); dist=min(l.distance(m_) for l in rl) if rl else 0
            sc_=-dist+0.3*min(h,30)+0.5*bq[0]
            if best is None or sc_>best[0]: best=(sc_,i,q_,j,h)
    return best
MK=[('A',pick(4,lambda L,S:L>=65 and S>=4,12))]
Hf=3.0; Wf=180/25.4; fig=plt.figure(figsize=(Wf,Hf))
ZM=60
for p,(key,cm,nm,ttl) in enumerate([('L1_dir',ncm,nnm,r'Façade nighttime noise ($L_{\mathrm{night}}$, dB)'),('sun_d',scm,snm,'Façade direct sunlight at the winter solstice (h/day)')]):
    ax=fig.add_axes([-0.01+p*0.5,0.02,0.52,1.12],projection='3d',computed_zorder=False); ax.patch.set_alpha(0)
    ax.add_collection3d(Poly3DCollection([[(0,0,0),(W,0,0),(W,H,0),(0,H,0)]],facecolor='#f7f7f4',edgecolor='#1a1a1a',linewidths=0.7,zorder=0))
    if rp: ax.add_collection3d(Poly3DCollection(rp,facecolor='#b9b9b5',edgecolor='none',zorder=1))
    walls,wc,roofs=build(key,cm,nm,'#dddddd')
    ax.add_collection3d(Poly3DCollection(walls+roofs,facecolors=wc+['#cdced1']*len(roofs),edgecolors='#55555a',linewidths=0.08,zorder=2))
    ax.set_xlim(0,W); ax.set_ylim(0,H); ax.set_zlim(0,ZM); ax.set_box_aspect((W,H,ZM),zoom=1.0); ax.set_axis_off()
    ax.view_init(elev=EL,azim=AZ); ax.set_proj_type('ortho')
    for lab_,bb in MK:
        if not bb: continue
        _,i,q,j,h=bb; xs_=co[i][:,0]; ys_=co[i][:,1]; mx=(xs_[q]+xs_[q+1])/2; my=(ys_[q]+ys_[q+1])/2; mz=(HE[j]+min(HE[j+1],h))/2
        ax.plot([mx,mx],[my,my],[mz,h+14],color='#111',lw=0.8,zorder=20); ax.text(mx,my,h+16,lab_,fontsize=9,ha='center',va='bottom',zorder=21,bbox=dict(fc='white',ec='#111',lw=0.6,boxstyle='circle,pad=0.25'))
    fig.text(0.01+p*0.5,0.985,'ab'[p],fontsize=9,ha='left',va='top',weight='bold'); fig.text(0.035+p*0.5,0.985,ttl,fontsize=8.5,ha='left',va='top')
    hd=[Patch(fc=c,ec='#888',lw=0.3,label=l) for c,l in zip(cm.colors,nlab if p==0 else slab)]
    fig.legend(handles=hd,loc='center',bbox_to_anchor=(0.25+p*0.5,0.06),ncol=len(hd),frameon=False,fontsize=7,handlelength=1.2,columnspacing=0.7,handletextpad=0.35)

print('MK',[(a,b[1:] if b else None) for a,b in MK])
fig.savefig(OUT+'.png',dpi=1000,facecolor='white'); fig.savefig(OUT+'.pdf',facecolor='white')
