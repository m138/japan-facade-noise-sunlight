# Download the PLATEAU building files of a city one by one and extract the footprints, heights, and numbers of stories. Resumable.
# PLATEAU bldg per mesh gml -> footprint + height parquet; resumable. usage: getcity.py CODE [CODE...]
import sys, json, os, subprocess
from multiprocessing import Pool
from lxml import etree
import numpy as np, pandas as pd, shapely
B='{http://www.opengis.net/citygml/building/2.0}'; G='{http://www.opengis.net/gml}'
def one(arg):
    try: return one_(arg)
    except Exception as e: print('ERR',arg[1]['code'],e,flush=True)
def one_(arg):
    code,x=arg; W=f'work/plateau/{code}'; out=f"{W}/pq/{x['code']}.parquet"
    if os.path.exists(out): return
    tmp=f"{W}/gml/{x['code']}.gml"
    r=subprocess.run(['curl','-sL','--retry','4','-m','1800','-o',tmp,x['url']])
    if r.returncode!=0 or not os.path.exists(tmp): print('FAIL',x['code'],flush=True); return
    rows=[]; nofp=0
    try:
        for ev,el in etree.iterparse(tmp, tag=B+'Building'):
            h=el.findtext(B+'measuredHeight'); sa=el.findtext(B+'storeysAboveGround')
            fp=el.find(B+'lod0RoofEdge')
            if fp is None: fp=el.find(B+'lod0FootPrint')
            polys=[]
            if fp is not None:
                for pl in fp.iter(G+'Polygon'):
                    ext=pl.find(G+'exterior')
                    if ext is None: continue
                    a=np.array(ext.findtext('.//'+G+'posList').split(),float).reshape(-1,3)
                    if len(a)>=4: polys.append(shapely.Polygon(np.c_[a[:,1],a[:,0]]))
            else: nofp+=1
            if polys:
                g=polys[0] if len(polys)==1 else shapely.union_all(polys)
                rows.append((el.get(G+'id'), float(h) if h else np.nan, float(sa) if sa else np.nan, shapely.to_wkb(g)))
            el.clear()
            while el.getprevious() is not None: del el.getparent()[0]
    except Exception as e:
        print('PARSE-ERR',x['code'],e,flush=True); os.remove(tmp); return
    pd.DataFrame(rows,columns=['gid','height','storeys','wkb']).to_parquet(out+'.tmp'); os.replace(out+'.tmp',out); os.remove(tmp)
    print(code,x['code'],len(rows),'nofp',nofp,flush=True)
if __name__=='__main__':
    jobs=[]
    for code in sys.argv[1:]:
        os.makedirs(f'work/plateau/{code}/pq',exist_ok=True); os.makedirs(f'work/plateau/{code}/gml',exist_ok=True)
        jobs+= [(code,x) for x in json.load(open(f'work/plateau/{code}.json'))['cities'][0]['files']['bldg']]
    print('files',len(jobs),flush=True)
    with Pool(int(os.environ.get("NP","4"))) as p: list(p.imap_unordered(one,jobs))
    print('ALL DONE',flush=True)
