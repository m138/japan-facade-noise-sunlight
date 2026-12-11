# Assemble the city-wide 3D views of the seven cities (noise and sunlight) with legends and a location map.
# 広域3次元図を7都市で組み、右下に7都市の位置図（h）を入れる（位置図は7都市の建物の範囲を囲む矩形に限り、国境は描かない）
# 使い方: python compose7h_en.py ja|en c7 出力名 [画像のフォルダ]　位置図の境界は basemap/ne_50m_admin_0_countries.geojson（Natural Earth、パブリックドメイン）
#   c7 = 7都市（1都市＝騒音・日照の2枚、横に2都市＝4列）、s5 = 東京・大阪以外の5都市（騒音・日照の2列×5行、補足図）
#   東京・大阪の画像はこのフォルダ、5都市の画像も wide3d7.py の出力をこのフォルダに置く
import sys, os, numpy as np, matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.patches import Patch
from PIL import Image
LANG=sys.argv[1]; MODE=sys.argv[2]; OUT=sys.argv[3]; D5=sys.argv[4] if len(sys.argv)>4 else 'figs'
HERE='figs'
mpl.rcParams.update({'font.family':'IPAGothic' if LANG=='ja' else 'DejaVu Sans','font.size':7,'pdf.fonttype':42})
ncl=['#f2f0e6','#fee8a0','#fdc46b','#f58b4c','#d9442f','#8f1023']; scl=['#3b4a5a','#5d7a8c','#8fb0b8','#cfdcc0','#f4e7a1','#f6c945','#e89a12']
if LANG=='ja':
    nlab=['45未満','45〜50','50〜55','55〜60','60〜65','65以上']; slab=['0','0〜1','1〜2','2〜3','3〜4','4〜5','5以上']
    NM={'sapporo':'札幌市','sendai':'仙台市','tokyo':'東京23区','nagoya':'名古屋市','osaka':'大阪市','hiroshima':'広島市','fukuoka':'福岡市'}
    T={'noise':'外壁面の夜間騒音（Lnight、dB）','sun':'南面の冬至の直達日照（時間/日）','f1':'図2'}
    TS={'noise':'夜間騒音','sun':'冬至の日照'}
else:
    nlab=['<45','45–50','50–55','55–60','60–65','≥65']; slab=['0','0–1','1–2','2–3','3–4','4–5','≥5']
    NM={'sapporo':'Sapporo','sendai':'Sendai','tokyo':'Tokyo (23 wards)','nagoya':'Nagoya','osaka':'Osaka','hiroshima':'Hiroshima','fukuoka':'Fukuoka'}
    T={'noise':'Façade nighttime noise ($L_{\\mathrm{night}}$, dB)','sun':'South-façade winter-solstice direct sunlight (h/day)','f1':'Fig. 2'}
    TS={'noise':'Nighttime noise','sun':'Winter sunlight'}
cities=['sapporo','sendai','tokyo','nagoya','osaka','hiroshima','fukuoka'] if MODE=='c7' else ['sapporo','sendai','nagoya','hiroshima','fukuoka']
K=2 if MODE=='c7' else 1          # 1行に並べる都市の数
def path(c,v,ext=False):
    d=HERE if c in ('tokyo','osaka') else D5
    return os.path.join(d,f'{c}_{v}'+('_ext.npy' if ext else '.png'))
ims={(c,v):Image.open(path(c,v)).convert('RGB') for c in cities for v in ['noise','sun']}
CROP={}
for c in cities:
    bb=[]
    for v in ['noise','sun']:
        a=np.asarray(ims[(c,v)]); m=(a.min(2)<245); ys,xs=np.nonzero(m)
        bb.append([np.quantile(xs,0.0005),np.quantile(xs,0.9995),np.quantile(ys,0.0005),np.quantile(ys,0.9995)])
    bb=np.array(bb); Wp,Hp=ims[(c,'noise')].size; pad=0.01*Wp
    l,r,t,b=max(0,bb[:,0].min()-pad),min(Wp,bb[:,1].max()+pad),max(0,bb[:,2].min()-pad),min(Hp,bb[:,3].max()+pad)
    CROP[c]=(int(l),int(t),int(r),int(b))
    for v in ['noise','sun']: ims[(c,v)]=ims[(c,v)].crop(CROP[c])
W=180/25.4; gap=0.012; pw=(1-gap*(2*K-1)-0.01)/(2*K)
tt=0.17; lg=0.05 if MODE=='c7' else 0.36; hd=0.3
rows=[cities[i:i+K] for i in range(0,len(cities),K)]
rh=[max(ims[(c,'noise')].size[1]/ims[(c,'noise')].size[0] for c in r)*W*pw for r in rows]
H=hd+sum(tt+h for h in rh)+lg+0.05
fig=plt.figure(figsize=(W,H))
# 列の見出し
for j in range(2*K):
    v=['noise','sun'][j%2]; x=0.005+j*(pw+gap)
    fig.text(x+pw/2,(H-0.02)/H,TS[v] if MODE=='c7' else T[v],ha='center',va='top',fontsize=7.2)
y=H-hd; n=0
for r,h in zip(rows,rh):
    for q,c in enumerate(r):
        for p,v in enumerate(['noise','sun']):
            j=q*2+p; x=0.005+j*(pw+gap); im=ims[(c,v)]; hh=W*pw*im.size[1]/im.size[0]
            ax=fig.add_axes([x,(y-hh)/H,pw,hh/H]); ax.imshow(im,interpolation='lanczos'); ax.axis('off')
            e=np.load(path(c,v,True)); x0,x1,y0,y1,cx,cy,kx,ky,EL,ROT,VE=e; Wp,Hp=Image.open(path(c,v)).size; l_,t_,r_,b_=CROP[c]
            if p==0:
                fig.text(x,(y+0.02)/H,f'{"abcdefg"[n]}　{NM[c]}' if LANG=='ja' else f'{"abcdefg"[n]}  {NM[c]}',fontsize=7.2,ha='left',va='bottom',weight='bold' if LANG=='en' else 'normal')
                Lf=10000/(x1-x0)*Wp/(r_-l_)*pw; xe=x+2*pw+gap-0.005; yb=(y+0.045)/H   # 縮尺棒は右（日照）の図の題の行に
                fig.add_artist(plt.Line2D([xe-Lf,xe],[yb,yb],color='#222',lw=1.0,solid_capstyle='butt',transform=fig.transFigure))
                fig.text(xe-Lf-0.006,yb,'10 km',fontsize=5.5,ha='right',va='center')
            if c=='tokyo':
                X=(139.724280-cx)*kx; Y=(35.711121-cy)*ky*np.sin(np.radians(EL))
                px=(X-x0)/(x1-x0)*Wp-l_; py=(1-(Y-y0)/(y1-y0))*Hp-t_
                ax.plot(px,py,'o',ms=5 if MODE=='c7' else 7,mfc='none',mec='#111',mew=0.7); ax.text(px+40,py-30,T['f1'],fontsize=5.5,ha='left',va='bottom')
        n+=1
    y=y-h-tt

# ---- 凡例（右下の区画の左側に2段ずつ）と位置図（右下の区画の右側）----
import geopandas as gpd
y_top=y+tt+rh[-1]                       # 最終行（福岡）の図の上端（インチ）
xr0=0.005+2*(pw+gap); wr=2*pw+gap        # 右下の区画（横）
cxl=xr0+wr*0.30
for p,(cl,lb) in enumerate([(ncl,nlab),(scl,slab)]):
    hdl=[Patch(fc=c_,ec='#888',lw=0.3,label=l) for c_,l in zip(cl,lb)]
    hdl=[hdl[i] for i in ([0,3,1,4,2,5] if p==0 else [0,4,1,5,2,6,3])]   # 2段で左から右へ読めるように並べ替え
    yt=y_top-0.05-p*0.62; ylg=yt-0.22
    fig.text(cxl,yt/H,T['noise'] if p==0 else T['sun'],ha='center',va='center',fontsize=6.3)
    fig.legend(handles=hdl,loc='center',bbox_to_anchor=(cxl,ylg/H),ncol=(3 if p==0 else 4),frameon=False,fontsize=5.8,handlelength=1.0,columnspacing=0.6,handletextpad=0.3,labelspacing=0.3)
# 位置図
LON0,LON1,LAT0,LAT1=130.03,141.51,33.42,43.19   # 7都市のPLATEAU建物の経緯度の範囲（外接矩形）
asp=1/np.cos(np.radians(38.3))
mh=(y_top+0.17)-0.06                     # 高さ（インチ）：福岡の題の行から下端まで
mw=mh*(LON1-LON0)/((LAT1-LAT0)*asp)       # 縦横比を保つ幅
mx1=xr0+wr; mx0=mx1-mw/W
axm=fig.add_axes([mx0,0.06/H,mw/W,mh/H])
g=gpd.read_file(os.path.join(HERE,'basemap','ne_50m_admin_0_countries.geojson'))
land=gpd.GeoDataFrame(geometry=[g.clip((LON0-1,LAT0-1,LON1+1,LAT1+1)).union_all()],crs=g.crs)   # 陸地を一つにまとめ、国境は描かない
land.plot(ax=axm,color='#d9d9d9',edgecolor='#8c8c8c',lw=0.3)
import matplotlib.patheffects as pe
for la in (35,40):
    axm.axhline(la,color='#9a9a9a',lw=0.3,ls=(0,(2,2)),zorder=0.5)
    axm.text(LON1-0.15,la+0.08,f'{la}°N',fontsize=4.8,color='#555',ha='right',va='bottom',path_effects=[pe.withStroke(linewidth=1.0,foreground='white')])
# 各都市の気象台の位置（表Bの緯度と同じ）
P=[('sapporo',141.328,43.060,(-0.35,0.0),'right'),('sendai',140.897,38.262,(-0.35,0.0),'right'),('tokyo',139.750,35.692,(-0.15,0.55),'right'),
   ('nagoya',136.965,35.167,(0.3,-0.75),'left'),('osaka',135.518,34.682,(0.0,-0.8),'center'),('hiroshima',132.462,34.398,(0.0,0.75),'center'),('fukuoka',130.375,33.582,(-0.15,0.5),'left')]
import matplotlib.patheffects as pe
for c,lo,la,(dx,dy),ha in P:
    axm.plot(lo,la,'o',ms=2.6,mfc='#111',mec='white',mew=0.4,zorder=3)
    nm=NM[c].replace('市','').replace('23区','') if LANG=='ja' else NM[c].replace(' (23 wards)','')
    axm.text(lo+dx,la+dy,nm,fontsize=5.5,ha=ha,va='center',zorder=4,path_effects=[pe.withStroke(linewidth=1.2,foreground='white')])
axm.set_xlim(LON0,LON1); axm.set_ylim(LAT0,LAT1); axm.set_aspect(asp); axm.set_xticks([]); axm.set_yticks([]); axm.set_xlabel(''); axm.set_ylabel('')
for s in axm.spines.values(): s.set_color('#888'); s.set_linewidth(0.4)
fig.text(mx0 if LANG=='ja' else mx1,(y_top+0.17+0.02)/H,'h　7都市の位置' if LANG=='ja' else 'h  Locations of the seven cities',fontsize=7.2,ha='left' if LANG=='ja' else 'right',va='bottom',weight='bold' if LANG=='en' else 'normal')
fig.savefig(OUT+'.png',dpi=600,facecolor='white'); fig.savefig(OUT+'.pdf',dpi=600,facecolor='white')
print(OUT,round(W,2),round(H,2))
