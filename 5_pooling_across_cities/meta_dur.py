# Pool the listing-duration estimates of the seven cities for each definition of listing duration.
import glob, numpy as np, pandas as pd
R='data/'
rows=[l.strip().split(',')[1:] for f in glob.glob(R+'results/'+(__import__('sys').argv[1] if len(__import__('sys').argv)>1 else 'duration_J')+'_*.txt') for l in open(f,encoding='utf-8') if l.startswith('RESULT,')]
D=pd.DataFrame(rows,columns=['city','tag','cl','k','b','se','n','nb'])
for c in ['b','se']: D[c]=D[c].astype(float)
D['def']=D.tag.str[0]; D['m']=D.tag.str[2:]
order=['sapporo','sendai','tokyo','nagoya','osaka','hiroshima','fukuoka']
def pooled(z):
    w=1/z.se**2; fe=(w*z.b).sum()/w.sum(); sfe=w.sum()**-.5; Q=(w*(z.b-fe)**2).sum(); k=len(z)
    tau2=max(0,(Q-(k-1))/(w.sum()-(w**2).sum()/w.sum())); wr=1/(z.se**2+tau2); re=(wr*z.b).sum()/wr.sum(); sre=wr.sum()**-.5
    I2=max(0,(Q-(k-1))/Q)*100 if Q>0 else 0
    return fe,sfe,re,sre,Q,I2
print('## 掲載期間：日照1時間あたり（%）M2、250 mクラスタ')
for d in 'ABCDEF':
    z=D[(D['def']==d)&(D.m=='M2')&(D.cl=='mesh250')&(D.k=='sun')].set_index('city').loc[order].reset_index()
    fe,sfe,re,sre,Q,I2=pooled(z)
    cells=' '.join(f'{c[:3]} {b:+.2f}({s:.2f})' for c,b,s in zip(z.city,z.b,z.se))
    print(f'{d}: FE {fe:.3f} ({sfe:.3f}) [{fe-1.96*sfe:.2f}, {fe+1.96*sfe:.2f}] RE {re:.3f} ({sre:.3f}) Q={Q:.1f} I2={I2:.0f}% | {cells}')
print('\n## 東京・大阪の主な係数')
for c in ['tokyo','osaka']:
    for k,m,cl in [('sun','M2','mesh250'),('sun','M2','muni'),('sun','M4','muni'),('wa_5','M1','muni'),('wa_5','M2','muni'),('H60_65','M4','muni'),('H65p','M4','muni'),('H55_60','M4','muni'),('H50_55','M4','muni')]:
        z=D[(D.city==c)&(D.m==m)&(D.cl==cl)&(D.k==k)].set_index('def').loc[list('ABCDEF')]
        print(c,k,m,cl,' '.join(f'{d} {r.b:+.2f}({r.se:.2f})[{r.b-1.96*r.se:.2f},{r.b+1.96*r.se:.2f}]' for d,r in z.iterrows()), 'N', ' '.join(str(int(x)) for x in z.n))
