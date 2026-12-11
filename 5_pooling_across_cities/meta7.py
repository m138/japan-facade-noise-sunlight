# Compare the sunlight estimates of the seven cities with the climate of each city and pool them.
# 7都市の推定値（city7_J の RESULT 行）を気候と比べる（事前計画 3.7）
import glob, numpy as np, pandas as pd
R='data/'
rows=[l.strip().split(',')[1:] for f in glob.glob(R+'results/city7_J_*.txt') for l in open(f,encoding='utf-8') if l.startswith('RESULT,')]
D=pd.DataFrame(rows,columns=['city','m','k','b','se','se_ward','n','nb']); 
for c in ['b','se','se_ward']: D[c]=D[c].astype(float)
C=pd.read_csv(R+'climate/city_climate.csv'); C['city']=C['都市'].map({'札幌':'sapporo','仙台':'sendai','東京':'tokyo','名古屋':'nagoya','大阪':'osaka','広島':'hiroshima','福岡':'fukuoka'})
C['hdd']=C['暖房度日18']/1000; C['wsun']=C['冬12_2月日照時間']/100
order=['sapporo','sendai','tokyo','nagoya','osaka','hiroshima','fukuoka']
def pooled(z):
    w=1/z.se**2; fe=(w*z.b).sum()/w.sum(); sfe=w.sum()**-.5; Q=(w*(z.b-fe)**2).sum(); k=len(z)
    tau2=max(0,(Q-(k-1))/(w.sum()-(w**2).sum()/w.sum())); wr=1/(z.se**2+tau2); re=(wr*z.b).sum()/wr.sum(); sre=wr.sum()**-.5
    I2=max(0,(Q-(k-1))/Q)*100 if Q>0 else 0
    return fe,sfe,re,sre,Q,I2,tau2
def wls(z,x):
    X=np.c_[np.ones(len(z)),z[x].values]; W=np.diag(1/z.se.values**2); A=np.linalg.inv(X.T@W@X); b=A@X.T@W@z.b.values
    # 誤差は推定値の標準誤差のみ（固定効果のメタ回帰）＋残差の過分散を補正
    e=z.b.values-X@b; phi=max(1,(e**2/z.se.values**2).sum()/(len(z)-2)); se=np.sqrt(np.diag(A)*phi)
    return b[1],se[1],phi
out=[]
for m,k,lab in [('C1','wa_5','①南向きの上乗せ（対北、%）'),('C2','sun','②冬至の日照1時間あたり（%）'),('C5','wst','夏至の西日1時間あたり（%）'),('C4','sunSx','偽薬（%）'),('C6','sun','掲載期間：日照1時間あたり（%）'),('C3','S_0','南向き・日照0時間（対北、%）'),('C3','S_4p','南向き・日照4時間以上（対北、%）')]:
    z=D[(D.m==m)&(D.k==k)].merge(C,on='city').set_index('city').loc[order].reset_index()
    print('\n##',lab); print(z[['city','b','se','se_ward','n','hdd','wsun']].round(3).to_string(index=False))
    fe,sfe,re,sre,Q,I2,t2=pooled(z); print(f'  併合 固定 {fe:.3f}（{sfe:.3f}） 変量 {re:.3f}（{sre:.3f}） Q={Q:.1f} I2={I2:.0f}%')
    for x in ['hdd','wsun']:
        s,ss,phi=wls(z,x); z2=z[z.city!='sapporo']; s2,ss2,_=wls(z2,x)
        print(f'  傾き {x}: 7都市 {s:.3f}（{ss:.3f}）／札幌を除く {s2:.3f}（{ss2:.3f}）')
