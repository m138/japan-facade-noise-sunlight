# Pool the comparison of spatial resolutions across the seven cities (sums of counts; inverse-variance pooling of coefficients).
# 第17版 res_J の結果を7都市で集計（分類は件数の合計、回帰は逆分散で併合）。使い方: python3 pool_res.py results7 出力の頭
import sys, glob, os, numpy as np, pandas as pd
R, OUT = sys.argv[1], sys.argv[2]
JA = {'東京': 'tokyo', '大阪': 'osaka', '札幌': 'sapporo', '仙台': 'sendai', '名古屋': 'nagoya', '広島': 'hiroshima', '福岡': 'fukuoka'}
L = [l.rstrip('\n').split(',') for f in sorted(glob.glob(os.path.join(R, 'res_*.txt'))) for l in open(f, encoding='utf-8')]
def tab(tag, cols):
    z = [x[1:] for x in L if x[0] == tag and x[1] != '都市']
    if not z: return pd.DataFrame(columns=cols)
    D = pd.DataFrame(z, columns=cols)
    for c in cols:
        try: D[c] = pd.to_numeric(D[c])
        except Exception: pass
    return D
o = open(OUT + '_summary.txt', 'w', encoding='utf-8')
def P(*a):
    s = ' '.join(str(x) for x in a); print(s); o.write(s + '\n')
S = tab('SAMPLE', ['city', 'n', 'nb', 'nmuni', 'nmesh']); P(S.to_string(index=False)); P('合計', S.n.sum(), S.nb.sum())
sc = ['sd', 'sad', 'sd2', 'sx', 'sr', 'sxx', 'srr', 'sxr']
NS = tab('NSUM', ['city', 'v', 'n', 'r65', 'x65', 'tp', 'fn', 'fp', 'fp55', 'fp50', 'same'] + sc)
def summ(G, extra):
    n = G.n; mae = G.sad / n; md = G.sd / n
    cov = G.sxr / n - (G.sx / n) * (G.sr / n); vx = G.sxx / n - (G.sx / n) ** 2; vr = G.srr / n - (G.sr / n) ** 2
    G = G.assign(mae=mae.round(2), mdiff=md.round(2), corr=(cov / np.sqrt(vx * vr)).round(3)); return G[extra + ['mae', 'mdiff', 'corr']]
for lab, cs in [('7都市', None), ('東京', ['東京']), ('大阪', ['大阪'])]:
    G = (NS if cs is None else NS[NS.city.isin(cs)]).groupby('v', sort=False).sum(numeric_only=True)
    G['感度%'] = (100 * G.tp / (G.tp + G.fn)).round(1); G['陽性的中%'] = (100 * G.tp / G.x65).round(1); G['過大のうち55未満%'] = (100 * G.fp55 / G.x65).round(1); G['5区分一致%'] = (100 * G.same / G.n).round(1)
    P(f'\n== 騒音 {lab}（基準＝D）'); P(summ(G.reset_index(), ['v', 'n', 'r65', 'x65', 'tp', 'fn', 'fp', 'fp55', '感度%', '陽性的中%', '過大のうち55未満%', '5区分一致%']).to_string(index=False))
SS = tab('SSUM', ['city', 'sub', 'v', 'n', 'r0', 'r0x4', 'r0x0', 'r4', 'r4x0', 'r4x4', 'same'] + sc)
for lab, cs in [('7都市', None), ('東京', ['東京']), ('大阪', ['大阪'])]:
    G = (SS if cs is None else SS[SS.city.isin(cs)]).groupby(['sub', 'v'], sort=False).sum(numeric_only=True)
    G['0時間を4時間以上%'] = (100 * G.r0x4 / G.r0).round(1); G['0時間を0時間%'] = (100 * G.r0x0 / G.r0).round(1); G['4区分一致%'] = (100 * G.same / G.n).round(1)
    P(f'\n== 日照 {lab}（基準＝D）'); P(summ(G.reset_index(), ['sub', 'v', 'n', 'r0', 'r0x4', '0時間を4時間以上%', '0時間を0時間%', '4区分一致%']).to_string(index=False))
NBd = tab('NBAND', ['city', 'band', 'n', 'so', 'sao', 'sh', 'sah', 'h3', 'chg', 'up65', 'dn65', 'b65q55'])
SBd = tab('SBAND', ['city', 'band', 'sub', 'n', 'so', 'sao', 'sh', 'sah', 'h1', 'chg', 'c0d1', 'c1d0', 'c4d0'])
for lab, cs in [('7都市', None), ('東京', ['東京']), ('大阪', ['大阪'])]:
    G = (NBd if cs is None else NBd[NBd.city.isin(cs)]).groupby('band', sort=False).sum(numeric_only=True)
    G = G.assign(方位平均=(G.so / G.n).round(2), 高さ平均=(G.sh / G.n).round(2), 高さ絶対=(G.sah / G.n).round(2), 高さ3dB以上=(100 * G.h3 / G.n).round(1), 区分変化=(100 * G.chg / G.n).round(1))
    P(f'\n== 騒音 階の帯 {lab}'); P(G[['n', '方位平均', '高さ平均', '高さ絶対', '高さ3dB以上', '区分変化', 'up65', 'dn65', 'b65q55']].to_string())
    G = (SBd if cs is None else SBd[SBd.city.isin(cs)]).groupby(['sub', 'band'], sort=False).sum(numeric_only=True)
    G = G.assign(方位平均=(G.so / G.n).round(2), 高さ平均=(G.sh / G.n).round(2), 高さ絶対=(G.sah / G.n).round(2), 高さ1時間以上=(100 * G.h1 / G.n).round(1), 区分変化=(100 * G.chg / G.n).round(1))
    P(f'\n== 日照 階の帯 {lab}'); P(G[['n', '方位平均', '高さ平均', '高さ絶対', '高さ1時間以上', '区分変化', 'c0d1', 'c1d0', 'c4d0']].to_string())
V = tab('VAR', ['city', 'v', 'n', 'vt', 'vw']); V['nvt'] = V.n * V.vt; V['nvw'] = V.n * V.vw
G = V.groupby('v', sort=False).sum(numeric_only=True); G['建物内の割合%'] = (100 * G.nvw / G.nvt).round(1); P('\n== 分散'); P(G[['n', '建物内の割合%']].to_string())
H = tab('HET', ['city', 'k', 'v']); P('\n== 建物内のばらつき（7都市の合計）'); P(H.groupby('k', sort=False).v.sum().to_string())
# 回帰
z = [x[1:] for x in L if x[0] == 'RESULT']
D = pd.DataFrame(z, columns=['city', 'm', 'k', 'b', 's250', 'smuni', 'n', 'nb'])
for c in ['b', 's250', 'smuni']: D[c] = D[c].astype(float)
D['city'] = D.city.map(lambda c: JA.get(c, c)); D['sprim'] = np.where(D.city.isin(['tokyo', 'osaka']), D.smuni, D.s250)
def pool(b, s):
    w = 1 / s ** 2; fe = (w * b).sum() / w.sum(); sfe = w.sum() ** -.5; Q = (w * (b - fe) ** 2).sum(); k = len(b)
    t2 = max(0, (Q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum())) if k > 1 else 0; wr = 1 / (s ** 2 + t2); re = (wr * b).sum() / wr.sum(); sre = wr.sum() ** -.5
    return fe, sfe, re, sre, (max(0, (Q - (k - 1)) / Q) * 100 if Q > 0 else 0)
Pd = []
for (m, k), g in D.groupby(['m', 'k']):
    for sv in ('sprim', 's250'):
        fe, sfe, re, sre, I2 = pool(g.b.values, g[sv].values); Pd.append(dict(m=m, k=k, se=sv, ncity=len(g), fe=fe, lo=fe - 1.96 * sfe, hi=fe + 1.96 * sfe, re=re, rlo=re - 1.96 * sre, rhi=re + 1.96 * sre, I2=I2))
Pd = pd.DataFrame(Pd); Pd.to_csv(OUT + '_pooled.csv', index=False); D.to_csv(OUT + '_city.csv', index=False)
P('\n== 回帰の併合（主の標準誤差）'); P(Pd[(Pd.se == 'sprim') & ~Pd.k.str.startswith('wa_')].round(3).to_string(index=False))
o.close()
