# Download the PLATEAU building files of Osaka City one by one and extract the footprints and heights. Resumable.
# 大阪市のPLATEAU建築物モデル（メッシュ別gml）を1ファイルずつ取得して輪郭と高さを取り出す。再開可能。
# usage: parse_osaka.py osaka.json workdir part nparts
import sys, json, os, subprocess
from lxml import etree
import numpy as np, pandas as pd, shapely
NS={'bldg':'http://www.opengis.net/citygml/building/2.0','gml':'http://www.opengis.net/gml'}
B='{%s}'%NS['bldg']; G='{%s}'%NS['gml']
fl=json.load(open(sys.argv[1]))['cities'][0]['files']['bldg']; W=sys.argv[2]; part=int(sys.argv[3]); n=int(sys.argv[4])
for i,x in enumerate(fl):
    if i%n!=part: continue
    out=f"{W}/pq/{x['code']}.parquet"
    if os.path.exists(out): continue
    tmp=f"{W}/gml/{x['code']}.gml"
    r=subprocess.run(['curl','-sL','--retry','4','-m','1800','-o',tmp,x['url']])
    if r.returncode!=0 or not os.path.exists(tmp): print('FAIL',x['code'],flush=True); continue
    rows=[]
    try:
        for ev,el in etree.iterparse(tmp, tag=B+'Building'):
            h=el.findtext(B+'measuredHeight'); sa=el.findtext(B+'storeysAboveGround'); us=el.findtext(B+'usage')
            fp=el.find(B+'lod0RoofEdge')
            if fp is None: fp=el.find(B+'lod0FootPrint')
            polys=[]
            if fp is not None:
                for pl in fp.iter(G+'Polygon'):
                    ext=pl.find(G+'exterior')
                    if ext is None: continue
                    a=np.array(ext.findtext('.//'+G+'posList').split(),float).reshape(-1,3)
                    if len(a)>=4: polys.append(shapely.Polygon(np.c_[a[:,1],a[:,0]]))
            if polys:
                g=polys[0] if len(polys)==1 else shapely.union_all(polys)
                rows.append((el.get(G+'id'), float(h) if h else np.nan, float(sa) if sa else np.nan, us, shapely.to_wkb(g)))
            el.clear()
            while el.getprevious() is not None: del el.getparent()[0]
    except Exception as e:
        print('PARSE-ERR',x['code'],e,flush=True); os.remove(tmp); continue
    pd.DataFrame(rows,columns=['gid','height','storeys','usage','wkb']).to_parquet(out+'.tmp'); os.replace(out+'.tmp',out); os.remove(tmp)
    print(x['code'],len(rows),x['features'],flush=True)
