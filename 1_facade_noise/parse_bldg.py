# Read the PLATEAU CityGML archive of one municipality and write the building footprints and heights (used for the wards of Tokyo).
# PLATEAU CityGML (bldg) -> footprints (lon/lat) + height. usage: parse_bldg.py citygml.zip out.parquet
import sys, zipfile, io
from lxml import etree
import numpy as np, pandas as pd, shapely
NS={'bldg':'http://www.opengis.net/citygml/building/2.0','gml':'http://www.opengis.net/gml','uro':'https://www.geospatial.jp/iur/uro/3.1'}
B='{%s}'%NS['bldg']; G='{%s}'%NS['gml']
z=zipfile.ZipFile(sys.argv[1]); rows=[]
for inf in z.infolist():
    if '/bldg/' not in inf.filename or not inf.filename.endswith('.gml'): continue
    with z.open(inf) as f:
        for ev,el in etree.iterparse(f, tag=B+'Building'):
            h=el.findtext(B+'measuredHeight'); sa=el.findtext(B+'storeysAboveGround'); us=el.findtext(B+'usage')
            fp=el.find(B+'lod0RoofEdge'); 
            if fp is None: fp=el.find(B+'lod0FootPrint')
            polys=[]
            if fp is not None:
                for pl in fp.iter(G+'Polygon'):
                    ext=pl.find(G+'exterior')
                    if ext is None: continue
                    t=ext.findtext('.//'+G+'posList')
                    a=np.array(t.split(),float).reshape(-1,3)
                    if len(a)>=4: polys.append(shapely.Polygon(np.c_[a[:,1],a[:,0]]))
            if polys:
                g=polys[0] if len(polys)==1 else shapely.union_all(polys)
                rows.append((el.get(G+'id'), float(h) if h else np.nan, float(sa) if sa else np.nan, us, shapely.to_wkb(g)))
            el.clear()
            while el.getprevious() is not None: del el.getparent()[0]
    print(inf.filename, len(rows), flush=True)
df=pd.DataFrame(rows,columns=['gid','height','storeys','usage','wkb'])
df.to_parquet(sys.argv[2]); print(df.describe())
print(df.usage.value_counts().head(10))
