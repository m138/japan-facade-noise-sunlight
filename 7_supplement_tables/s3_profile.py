# Summary of the façade noise tables by city: buildings at 65 dB or higher with and without screening, and noise by height.
import sys, numpy as np, pyarrow.parquet as pq
files={'札幌':'data/plateauH/sapporo_bldgH.parquet','仙台':'data/plateauH/sendai_bldgH.parquet',
'東京23区':'data/plateau/tokyo23_bldgH.parquet',
'名古屋':'data/plateauH/nagoya_bldgH.parquet','大阪':'data/plateau/osaka_bldgH.parquet',
'広島':'data/plateauH/hiroshima_bldgH.parquet','福岡':'data/plateauH/fukuoka_bldgH.parquet'}
H=[1.5,4,7.5,10.5,13.5,18,25.5,36,50]
ks=[0,1,3,5,7]
for c,f in files.items():
    cols=['height']+[f'max0_h{k}' for k in ks]+[f'max1_h{k}' for k in ks]+[f'L1_dir{d}_h{k}' for d in range(1,9) for k in ks]
    t=pq.read_table(f,columns=cols).to_pandas()
    n=len(t); v=t['max1_h1'].notna()
    s0=(t['max0_h1']>=65).mean()*100; s1=(t['max1_h1']>=65).mean()*100
    hi0=t['max0_h1']>=60
    red=(t.loc[hi0,'max0_h1']-t.loc[hi0,'max1_h1']).mean()
    g=t[t['max1_h1']>=65]
    out=[c,n,f'{v.mean()*100:.1f}',f'{s0:.2f}',f'{s1:.2f}',f'{red:.1f}',len(g)]
    prof=[]
    for k in ks:
        gg=g[g['height']>=H[k]+1.5] if k>1 else g
        m=gg[f'max1_h{k}']; mn=gg[[f'L1_dir{d}_h{k}' for d in range(1,9)]].min(axis=1)
        prof.append(f'{H[k]}m:{m.mean():.1f}/{mn.mean():.1f}(n={m.notna().sum()})')
    print(*out, *prof, sep=' | ', flush=True)
