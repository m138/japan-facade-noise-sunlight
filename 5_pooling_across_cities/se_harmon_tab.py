# Pooled estimates when the clustering of the standard errors is made the same in all cities.
import numpy as np, pandas as pd, sys
D = pd.read_csv(sys.argv[1])
def pool(b, s):
    w = 1 / s ** 2; fe = (w * b).sum() / w.sum(); sfe = w.sum() ** -.5; Q = (w * (b - fe) ** 2).sum(); k = len(b)
    t2 = max(0, (Q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum())) if k > 1 else 0; wr = 1 / (s ** 2 + t2); re = (wr * b).sum() / wr.sum(); sre = wr.sum() ** -.5
    I2 = max(0, (Q - (k - 1)) / Q) * 100 if Q > 0 else 0
    return fe, sfe, re, sre, I2
def f(x, s, d):
    m = lambda v: (f"{v:.{d}f}").replace('-', '−')
    return f"{m(x)}（{m(x-1.96*s)}〜{m(x+1.96*s)}）"
ROWS = [('**募集家賃**',None,None,2),('真南向き（北向きと比べて）','R4','wa_5',2),('冬至の日照（1時間あたり）','R4','sun',3),('騒音 60〜65 dB','R4','H60_65',2),('騒音 65 dB以上','R4','H65p',2),('騒音 10 dBあたり（別の式）','R6','L10',2),('空の見える割合（0.1あたり）','R4','opn10',3),
        ('南寄り・日照0時間（表3）','K2','S_0',2),('南寄り・日照4時間以上（表3）','K2','S_4p',2),
        ('**広告掲載期間**',None,None,2),('真南向き（北向きと比べて）','D2','wa_5',2),('冬至の日照（1時間あたり）','D2','sun',2),('騒音 60〜65 dB','D2','H60_65',2),('騒音 65 dB以上','D2','H65p',2),('騒音 10 dBあたり（別の式）','D3','L10',2),('南寄り・日照4時間以上（北寄りと比べて）','D4','S_4p',2)]
hdr = ['説明変数','表2の方法（東京・大阪は市区町村、ほかは約250 m四方）','すべて約250 m四方','すべて市区町村（区）','各都市で大きい方','すべて約250 m四方の変量効果（I²）']
L = ['| ' + ' | '.join(hdr) + ' |', '|' + '---|'*len(hdr)]
for lab,m,k,d in ROWS:
    if m is None: L.append('| ' + lab + ' |' + ' |'*(len(hdr)-1)); continue
    z = D[(D.m==m)&(D.k==k)]; assert len(z)==7, (m,k,len(z))
    c=[]
    for sv in ['sprim','s250','smuni','smax']:
        fe,sfe,re,sre,I2 = pool(z.b.values, z[sv].values); c.append(f(fe,sfe,d))
    fe,sfe,re,sre,I2 = pool(z.b.values, z['s250'].values); c.append(f(re,sre,d)+f"（{I2:.0f}%）".replace('（','、').replace('）','') if False else f(re,sre,d)+f" I² {I2:.0f}%")
    L.append('| ' + ' | '.join([lab]+c) + ' |')
print('\n'.join(L))
