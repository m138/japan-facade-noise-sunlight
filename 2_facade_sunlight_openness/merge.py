# Join the tiles written by sunH.py into the sunlight table of a city.
import pandas as pd, glob, sys, numpy as np
reg,out=sys.argv[1],sys.argv[2]
fs=sorted(glob.glob(f'work/sun/{reg}/tiles/*.parquet')); T=pd.concat([pd.read_parquet(f) for f in fs if pd.read_parquet(f,columns=None).shape[1]>0],ignore_index=True).drop_duplicates('gid')
cols=['gid','height']+sorted([c for c in T if c not in('gid','height')],key=lambda c:(c[:3],int(c.split('_d')[1].split('_')[0]),int(c.split('_h')[1])))
for c in cols[2:]: T[c]=T[c].astype('float32')
T[cols].to_parquet(out); print(reg,len(T),'buildings',len(cols),'cols')
for k,n in [(5,'S'),(3,'E'),(7,'W'),(1,'N')]:
    print(n,{j:round(float(T[f'sun_d{k}_h{j}'].mean()),2) for j in (0,1,2,4,6,8)})
