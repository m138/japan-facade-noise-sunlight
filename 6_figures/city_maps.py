# Map of one city for the repository (maps/): the city-wide 3D panels drawn by wide3d7.py, noise above and sunlight below, with legends and a scale bar.
# usage: python city_maps.py CITY PANEL_DIR OUT.png      CITY = sapporo|sendai|tokyo|nagoya|osaka|hiroshima|fukuoka
#   PANEL_DIR holds CITY_noise.png, CITY_sun.png and the matching *_ext.npy files written by wide3d7.py.
import sys, os, textwrap, numpy as np, matplotlib as mpl
mpl.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from PIL import Image
C, D, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
mpl.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 6})
NM = {'sapporo': 'Sapporo', 'sendai': 'Sendai', 'tokyo': 'Tokyo (23 wards)', 'nagoya': 'Nagoya', 'osaka': 'Osaka', 'hiroshima': 'Hiroshima', 'fukuoka': 'Fukuoka'}[C]
LEG = {'noise': (['#f2f0e6', '#fee8a0', '#fdc46b', '#f58b4c', '#d9442f', '#8f1023'], ['<45', '45–50', '50–55', '55–60', '60–65', '≥65'],
                 'Estimated nighttime road traffic noise at façades ($L_{\\mathrm{night}}$, dB)'),
       'sun': (['#3b4a5a', '#5d7a8c', '#8fb0b8', '#cfdcc0', '#f4e7a1', '#f6c945', '#e89a12'], ['0', '0–1', '1–2', '2–3', '3–4', '4–5', '≥5'],
               'Estimated winter-solstice direct sunlight on south façades (h/day)')}
NOTE = ('View from the south at an elevation angle of 25°, with no vertical exaggeration. Façades are colored by the value at 4 m above ground '
        'for each of the eight orientations. Roofs are colored by the value of the noisiest façade (noise) or of the south façade (sunlight). '
        'Buildings without values are gray. Buildings: 3D city model PLATEAU (Ministry of Land, Infrastructure, Transport and Tourism of Japan), '
        'LOD1, processed by the author; the map was not made by the Ministry.')
ims = {v: Image.open(os.path.join(D, f'{C}_{v}.png')).convert('RGB') for v in ('noise', 'sun')}
Wp, Hp = ims['noise'].size
# crop both panels to the same box around the buildings
bb = []
for v in ('noise', 'sun'):
    a = np.asarray(ims[v]); ys, xs = np.nonzero(a.min(2) < 245)
    bb.append([np.quantile(xs, 0.0005), np.quantile(xs, 0.9995), np.quantile(ys, 0.0005), np.quantile(ys, 0.9995)])
bb = np.array(bb); pad = 0.01 * Wp
l, r, t, b = int(max(0, bb[:, 0].min() - pad)), int(min(Wp, bb[:, 1].max() + pad)), int(max(0, bb[:, 2].min() - pad)), int(min(Hp, bb[:, 3].max() + pad))
for v in ims: ims[v] = ims[v].crop((l, t, r, b))
w, h = ims['noise'].size
DPI = 600; M = 0.08                               # one pixel of a panel is one pixel of the map
iw, ih = w / DPI, h / DPI; CW = max(iw, 3.35); W = CW + 2 * M; xi = M + (CW - iw) / 2
note = textwrap.wrap(NOTE, int(CW / 0.0365)); LH = 0.083
H = M + 0.17 + 2 * (0.13 + 0.15 + 0.03 + ih + 0.05) + 0.12 + LH * len(note) + 0.05
fig = plt.figure(figsize=(W, H)); y = H - M
fig.text(M / W, y / H, NM, ha='left', va='top', fontsize=8, weight='bold'); y -= 0.17
for v in ('noise', 'sun'):
    cl, lb, ttl = LEG[v]
    fig.text(M / W, y / H, ttl, ha='left', va='top', fontsize=6.3); y -= 0.13
    fig.legend(handles=[Patch(fc=c_, ec='#888', lw=0.3, label=l_) for c_, l_ in zip(cl, lb)], loc='upper left', bbox_to_anchor=(M / W, y / H),
               ncol=len(cl), frameon=False, fontsize=6, handlelength=1.0, columnspacing=0.9, handletextpad=0.3, borderaxespad=0, borderpad=0)
    y -= 0.15 + 0.03
    ax = fig.add_axes([xi / W, (y - ih) / H, iw / W, ih / H]); ax.imshow(ims[v], interpolation='none'); ax.axis('off')
    y -= ih + 0.05
# scale bar (10 km in the horizontal direction) and notes
x0, x1 = np.load(os.path.join(D, f'{C}_noise_ext.npy'))[:2]          # horizontal extent of the uncropped panel (m)
Lf = 10000 / (x1 - x0) * Wp / DPI / W; xe = (xi + iw) / W; yb = (y - 0.04) / H
fig.add_artist(plt.Line2D([xe - Lf, xe], [yb, yb], color='#222', lw=0.9, solid_capstyle='butt', transform=fig.transFigure))
fig.text(xe - Lf - 0.008, yb, '10 km', fontsize=5.5, ha='right', va='center'); y -= 0.12
fig.text(M / W, y / H, '\n'.join(note), fontsize=5, ha='left', va='top', color='#333', linespacing=1.3)
fig.savefig(OUT, dpi=DPI, facecolor='white'); print(OUT, round(W * DPI), round(H * DPI))
