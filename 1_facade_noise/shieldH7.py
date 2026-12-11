# Nighttime road traffic noise at each façade at nine receptor heights, with screening by buildings (Sapporo, Sendai, Nagoya, Hiroshima, and Fukuoka).
"""PLATEAU建物による遮蔽を入れた夜間道路交通騒音（2021年）。建物の外壁の面ごとに計算する。shieldH.py（東京・大阪）を札幌・仙台・名古屋・広島・福岡に広げた版。
変更点は座標系（平面直角座標系）、偏りの補正に使う地方、地下の高速道路の扱い（OSM系のOverture道路データでトンネルの区間の近く30 m以内にある自動車専用道路の音源点を除く）だけ。
usage: shieldH7.py sapporo|sendai|nagoya|hiroshima|fukuoka bldg.parquet out_prefix [lon0 lon1 lat0 lat1]
受音点の高さを複数（HS）にした版。高さ4 mの列は shield2.py / shield3_osaka.py と同じ値になる。
受音点の高さは、自分の建物の高さ−1.5 m（4 m未満にはしない）を上限とする。
方法: 道路を10 m間隔の点音源に分け、受音点（外壁の辺の中点から0.3 m外側、高さ4 m）との見通し線が建物と交わる場合、
 その建物の上端を回る経路差からASJ RTN-Model 2018の回折補正（密粒舗装）を引く。複数の建物では減衰が最大のものを使う。減衰の上限は20 dB。"""
import pandas as pd, numpy as np, shapely, sys, os, geopandas as gpd, pyproj, time
from scipy.spatial import cKDTree
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,os.path.join(HERE,'..','4_listing_analysis')); import noise_lib as nl
S=os.path.join(HERE,'..','inputs'); REG=sys.argv.pop(1); HS=[1.5,4.0,7.5,10.5,13.5,18.0,25.5,36.0,50.0]; CUT=200.0; STEP=10.0; CAP=20.0; EPSG={'sapporo':6680,'sendai':6678,'nagoya':6675,'hiroshima':6671,'fukuoka':6670}[REG]
B=pd.read_parquet(sys.argv[1]); 
CORE=[float(v) for v in sys.argv[3:7]] if len(sys.argv)>=7 else None   # lon0 lon1 lat0 lat1：この範囲の建物だけ受音点を置く（外側は遮蔽物としてだけ使う）
g=shapely.from_wkb(B.wkb.values); tr=pyproj.Transformer.from_crs(6668,EPSG,always_xy=True)
g=shapely.transform(g,lambda c: np.c_[tr.transform(c[:,0],c[:,1])]); g=shapely.make_valid(g)
hb=B.height.where(B.height>0).fillna((B.storeys.where(B.storeys<200)*3.0)).fillna(7.0).clip(lower=2.5).values
ok=(shapely.area(g)>=10); g=g[ok]; hb=hb[ok]; gid=B.gid.values[ok]; print('buildings',len(g),flush=True)
cen=shapely.centroid(g); cx,cy=shapely.get_x(cen),shapely.get_y(cen)
# ---- sources (same as 02_noise.py, 2021) ----
V=pd.read_csv(f'{S}/national_validation_points.csv',dtype={'pref':str}); kanto={'sapporo':['01','02','03','04','05','06','07'],'sendai':['01','02','03','04','05','06','07'],'nagoya':['15','16','17','18','19','20','21','22','23'],'hiroshima':['31','32','33','34','35','36','37','38','39'],'fukuoka':['40','41','42','43','44','45','46','47']}[REG]   # 02_noise.py の地方区分
bias_gen=V[(V.grp=='gen')&V.pref.isin(kanto)].err.mean(); V['rtc']=V.rt.astype(str).str[0].where(V.rt.astype(str).str[0].isin(['1','2']),'other'); bias_mw=V[V.grp=='mw'].groupby('rtc').err.mean().to_dict()
prof=nl.night_profile(f'{S}/census27.csv')
G=gpd.read_parquet(f'{S}/geo/traffic_census_2021_converted.parquet'); bb=shapely.box(*tr.transform(cx.min()-500,cy.min()-500,direction='INVERSE'),*tr.transform(cx.max()+500,cy.max()+500,direction='INVERSE'))
G=G[G.intersects(bb)]; n=lambda c: pd.to_numeric(G[c],errors='coerce')
K=pd.DataFrame({'id':G.census.astype(str),'rt':G['道路種別'].astype(str).str.strip(),'muni':G['市区町村コード'].astype(str).str.zfill(5),'motorway':G['自動車専用道路の別'].astype(str).str.strip(),'oneway':G['一方通行フラグ'].astype(str).str.strip(),
 'u12s':n('昼間１２時間自動車類交通量（上下合計）／小型車（台）'),'u12l':n('昼間１２時間自動車類交通量（上下合計）／大型車（台）'),'u24s':n('２４時間自動車類交通量（上下合計）／小型車（台）'),'u24l':n('２４時間自動車類交通量（上下合計）／大型車（台）'),
 'd12s':np.nan,'d12l':np.nan,'d24s':np.nan,'d24l':np.nan,'roadw':n('幅員構成／道路部幅員（ｍ）'),'carw':n('幅員構成／車道部幅員（ｍ）'),'medw':n('幅員構成／中央帯幅員（ｍ）'),'vlim':n('指定最高速度（ｋｍ／ｈ）'),'route':G['路線名'].astype(str)})
K=gpd.GeoDataFrame(K,geometry=G.geometry.values,crs=G.crs)
SRC=nl.source_table(K.drop_duplicates('id'),prof).set_index('id'); K=K[K.id.isin(SRC.index[SRC.ok])].dissolve(by='id').reset_index().to_crs(EPSG)
rtc=K.rt.astype(str).str[0].where(K.rt.astype(str).str[0].isin(['1','2']),'other'); grp=SRC.loc[K.id,'grp'].values
b=np.where(grp=='mw',rtc.map(bias_mw).values,bias_gen); K['S']=SRC.loc[K.id,'S'].values*10**(-b/10); K['off']=SRC.loc[K.id,'off'].values
print('sections',len(K),flush=True)
K['hs']=np.where(grp=='mw',10.0,0.0)   # 自動車専用道路は高架とみなし音源の高さ10 m
sx=[];sy=[];sw=[];sh=[]
for geom,Sv,off,hs_ in zip(K.geometry.values,K.S.values,K.off.values,K.hs.values):
    for ln in getattr(geom,'geoms',[geom]):
        L=ln.length; k=max(1,int(round(L/STEP))); d=(np.arange(k)+0.5)*L/k; dl=L/k
        for o in ([0.0] if off==0 else [off,-off]):
            l2=ln if o==0 else shapely.offset_curve(ln,o)
            if l2.is_empty or l2.geom_type!='LineString': l2=ln
            p=shapely.line_interpolate_point(l2,d*l2.length/L); sx.append(shapely.get_x(p)); sy.append(shapely.get_y(p)); sw.append(np.full(k,Sv*dl*(1.0 if off==0 else 0.5))); sh.append(np.full(k,hs_))
if len(sx)==0:   # 200 m以内にセンサス道路がないタイル：すべて40 dB
    lon_,lat_=tr.transform(cx,cy,direction='INVERSE'); core=np.ones(len(g),bool) if CORE is None else (lon_>=CORE[0])&(lon_<CORE[1])&(lat_>=CORE[2])&(lat_<CORE[3])
    OUT=pd.DataFrame({'gid':gid,'height':hb,'lon':lon_,'lat':lat_,'area':shapely.area(g)})
    for j in range(len(HS)):
        for c in ('max0','max1','mean1'): OUT[f'{c}_h{j}']=np.float32(40.0)
    OUT[core].reset_index(drop=True).to_parquet(sys.argv[2]+'_bldgH.parquet'); print('no sources; done'); sys.exit(0)
sx=np.concatenate(sx);sy=np.concatenate(sy);sw=np.concatenate(sw); sh=np.concatenate(sh); print('sources',len(sx),flush=True)
# 地下の高速道路：Overture（2026-11-18）の motorway・trunk のトンネル区間から30 m以内の自動車専用道路の音源点を除く
T=pd.read_parquet(os.path.join(os.path.dirname(os.path.abspath(__file__)),'tunnels7.parquet')); T=T[(T.city==REG)&T['class'].isin(['motorway','trunk'])]
if len(T):
    tg=shapely.transform(shapely.from_wkb(T.tgeom.values),lambda c: np.c_[tr.transform(c[:,0],c[:,1])]); tt=shapely.STRtree(shapely.buffer(tg,30.0))
    ii,_=tt.query(shapely.points(sx,sy),predicate='intersects'); drop=np.zeros(len(sx),bool); drop[ii]=True; drop&=(sh>=10.0)
    print('tunnel source points dropped',int(drop.sum()),flush=True); sx,sy,sw,sh=sx[~drop],sy[~drop],sw[~drop],sh[~drop]
# ---- receptors: edge midpoints ----
gs=shapely.simplify(g,0.7); rx=[];ry=[];rb=[];rn=[];rl=[]
lon_,lat_=tr.transform(cx,cy,direction='INVERSE'); core=np.ones(len(g),bool) if CORE is None else (lon_>=CORE[0])&(lon_<CORE[1])&(lat_>=CORE[2])&(lat_<CORE[3]); print('core buildings',int(core.sum()),flush=True)
if core.sum()==0: pd.DataFrame().to_parquet(sys.argv[2]+'_bldgH.parquet'); sys.exit(0)
for i,p in enumerate(gs):
    if not core[i]: continue
    for poly in getattr(p,'geoms',[p]):
        if poly.geom_type!='Polygon' or poly.is_empty: continue
        c=np.asarray(shapely.geometry.polygon.orient(poly,1.0).exterior.coords); a=c[:-1]; e=c[1:]-a; L=np.hypot(e[:,0],e[:,1])
        for (ax,ay),(ex,ey),l in zip(a,e,L):
            if l<2.0: continue
            k=max(1,int(round(l/10.0))); nx,ny=ey/l,-ex/l   # outward normal (CCW ring)
            for t in (np.arange(k)+0.5)/k:
                rx.append(ax+ex*t+nx*0.3); ry.append(ay+ey*t+ny*0.3); rb.append(i); rn.append((np.degrees(np.arctan2(nx,ny))+360)%360); rl.append(l/k)
rx=np.array(rx);ry=np.array(ry);rb=np.array(rb);rn=np.array(rn);rl=np.array(rl); print('receptors',len(rx),flush=True)
tree=shapely.STRtree(g); st=cKDTree(np.c_[sx,sy]); NH=len(HS); E0=np.zeros((NH,len(rx))); E1=np.zeros((NH,len(rx))); capr=np.maximum(hb[rb]-1.5,4.0); t0=time.time(); nray=0
def dif(delta):
    out=np.zeros(len(delta)); m=delta>=1; out[m]=20+10*np.log10(delta[m]); m2=(delta>=0)&(delta<1); out[m2]=5+17.0*np.arcsinh(delta[m2]**0.414)
    m3=(delta<0)&(delta>-0.073); out[m3]=np.minimum(5,np.maximum(0,5-17.0*np.arcsinh(np.abs(delta[m3])**0.414))); return np.minimum(out,CAP)
CH=4000
for i0 in range(0,len(rx),CH):
    sl=slice(i0,i0+CH); nb=st.query_ball_point(np.c_[rx[sl],ry[sl]],CUT); ln=np.array([len(x) for x in nb])
    if ln.sum()==0: continue
    ri=np.repeat(np.arange(i0,min(i0+CH,len(rx))),ln); si=np.concatenate([np.asarray(x,dtype=int) for x in nb if len(x)])
    dx=sx[si]-rx[ri]; dy=sy[si]-ry[ri]; d=np.maximum(np.hypot(dx,dy),1.0); nray+=len(ri)
    lines=shapely.linestrings(np.stack([np.c_[sx[si],sy[si]],np.c_[rx[ri],ry[ri]]],axis=1)); q,bj=tree.query(lines,predicate='intersects')
    if len(q):
        a=np.clip(((cx[bj]-sx[si[q]])*(-dx[q])+(cy[bj]-sy[si[q]])*(-dy[q]))/d[q],1.0,np.maximum(d[q]-0.5,1.0))  # 音源から遮蔽建物（重心の射影）までの距離
        h=hb[bj]; hs=sh[si[q]]
    for j,H in enumerate(HS):
        HR=np.minimum(H,capr[ri]); e=sw[si]/(d*d+(HR-sh[si])**2); np.add.at(E0[j],ri,e); att=np.zeros(len(ri))
        if len(q):
            HQ=HR[q]; delta=np.hypot(a,h-hs)+np.hypot(d[q]-a,h-HQ)-np.hypot(d[q],HQ-hs); delta=np.where(h>hs+(HQ-hs)*a/d[q],delta,-1.0)
            np.maximum.at(att,q,dif(delta))
        np.add.at(E1[j],ri,e*10**(-att/10))
    if (i0//CH)%25==0: print(i0,len(rx),'rays',nray,round(time.time()-t0),'s',flush=True)
lon,lat=tr.transform(cx,cy,direction='INVERSE'); OUT=pd.DataFrame({'gid':gid,'height':hb,'lon':lon,'lat':lat})
dirn=(np.round(rn/45).astype(int)%8)+1   # 外壁の面が向く方位 1北 2北東 … 8北西
for j in range(NH):
    R=pd.DataFrame({'b':rb,'dir':dirn,'len':rl,'L0':10*np.log10(np.maximum(E0[j],1e-30)),'L1':10*np.log10(np.maximum(E1[j],1e-30))}); R.loc[E0[j]<=0,['L0','L1']]=np.nan
    for c in ('L0','L1'): R[c+'f']=np.clip(R[c].fillna(40),40,None); R['e'+c[1]]=10**(R[c+'f']/10)*R.len
    gb=R.groupby('b'); S_=pd.DataFrame({f'max0_h{j}':gb.L0f.max(),f'max1_h{j}':gb.L1f.max(),f'mean1_h{j}':10*np.log10(gb.e1.sum()/gb.len.sum())})
    dd=R.groupby(['b','dir']).agg(e=('e1','sum'),l=('len','sum')); dd['L']=10*np.log10(dd.e/dd.l); dd=dd.L.unstack().rename(columns=lambda k:f'L1_dir{k}_h{j}')
    OUT=OUT.join(S_.astype('float32')).join(dd.astype('float32'))
OUT=OUT[core].reset_index(drop=True); OUT.to_parquet(sys.argv[2]+'_bldgH.parquet'); print('done',round(time.time()-t0),'s')
