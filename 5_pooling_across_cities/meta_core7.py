# Pool the main estimates of the seven cities (inverse-variance fixed effect, DerSimonian and Laird random effects, I²).
# 第16版 core7_J の RESULT 行を都市で併合（7都市・東京大阪以外の5都市）。SEは 250 m四方（s250）と、各都市で大きい方（smax）の2通り。
import sys, glob, os, numpy as np, pandas as pd
R = sys.argv[1]; OUT = sys.argv[2]
JA = {'東京': 'tokyo', '大阪': 'osaka', '札幌': 'sapporo', '仙台': 'sendai', '名古屋': 'nagoya', '広島': 'hiroshima', '福岡': 'fukuoka'}
rows = [l.strip().split(',')[1:] for f in glob.glob(os.path.join(R, 'core7_*.txt')) for l in open(f, encoding='utf-8') if l.startswith('RESULT,')]
D = pd.DataFrame(rows, columns=['city', 'm', 'k', 'b', 's250', 'smuni', 'n', 'nb']); D['city'] = D.city.map(lambda c: JA.get(c, c))
for c in ['b', 's250', 'smuni']: D[c] = D[c].astype(float)
for c in ['n', 'nb']: D[c] = D[c].astype(int)
D['smax'] = D[['s250', 'smuni']].max(1)
D['sprim'] = np.where(D.city.isin(['tokyo', 'osaka']), D.smuni, D.s250)   # 主：東京・大阪は区、他の5都市は250 m四方（草稿の東京・大阪の区間と同じ）
def pool(b, s):
    w = 1 / s ** 2; fe = (w * b).sum() / w.sum(); sfe = w.sum() ** -.5; Q = (w * (b - fe) ** 2).sum(); k = len(b)
    t2 = max(0, (Q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum())) if k > 1 else 0; wr = 1 / (s ** 2 + t2); re = (wr * b).sum() / wr.sum(); sre = wr.sum() ** -.5
    I2 = max(0, (Q - (k - 1)) / Q) * 100 if Q > 0 else 0
    return fe, sfe, re, sre, I2
P = []
for (m, k), z in D.groupby(['m', 'k']):
    for grp, cs in [('all7', None), ('other5', ['sapporo', 'sendai', 'nagoya', 'hiroshima', 'fukuoka'])]:
        q = z if cs is None else z[z.city.isin(cs)]
        if len(q) < 2: continue
        for sv in ('sprim', 's250', 'smax'):
            fe, sfe, re, sre, I2 = pool(q.b.values, q[sv].values)
            P.append(dict(m=m, k=k, grp=grp, se=sv, ncity=len(q), N=int(q.n.sum()), fe=fe, sfe=sfe, re=re, sre=sre, I2=I2))
P = pd.DataFrame(P); P.to_csv(OUT + '_pooled.csv', index=False); D.to_csv(OUT + '_city.csv', index=False)
print(D.pivot_table(index=['m', 'k'], columns='city', values='b').round(3).to_string())
if len(P): print(P[P.se == 'sprim'].round(3).to_string(index=False))
