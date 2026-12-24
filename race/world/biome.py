# Biomes around the stations from the land-type field of NOAA's HRRR. Idea: Michael Hugh Harrington. Patent Pending.   -> biome.npz
import sys, numpy as np, requests, eccodes, pandas as pd
from scipy.ndimage import uniform_filter
u = 'https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.20240715/conus/hrrr.t18z.wrfsfcf00.grib2'; L = [x.split(':') for x in requests.get(u + '.idx').text.strip().split('\n')]
print([x[3:5] for x in L if x[3] in ('VGTYP', 'LAND', 'VEG', 'SFCR', 'SOTYP')])
def f(n):
    k = [i for i, x in enumerate(L) if x[3] == n][0]; g = eccodes.codes_new_from_message(requests.get(u, headers={'Range': f'bytes={L[k][1]}-{int(L[k + 1][1]) - 1}'}).content); v = eccodes.codes_get_values(g).reshape(1059, 1799); eccodes.codes_release(g); return v
V = np.round(f('VGTYP')).astype(int); print(dict(zip(*np.unique(V, return_counts=True))))
# MODIS/IGBP classes as used in the HRRR: 1-5 forest, 6-7 shrub, 8-9 savanna, 10 grass, 11 wetland, 12+14 crops, 13 town, 15 snow/ice, 16 bare, 17+21 water, 18-20 tundra
G = {'forest': (1, 2, 3, 4, 5), 'shrub and desert': (6, 7), 'savanna': (8, 9), 'grassland': (10,), 'wetland': (11,), 'cropland': (12, 14), 'town': (13,), 'water': (17, 21, 0), 'bare, ice, tundra': (15, 16, 18, 19, 20)}
P = np.load('../ingr/points.npz'); j, i = np.round(P['j']).astype(int), np.round(P['i']).astype(int); N, X = [], []
for n, c in G.items():
    m = np.isin(V, c).astype(np.float32)
    for s, nm in ((5, '10 mi'), (19, '35 mi'), (55, '100 mi')): N.append(f'{n}, {nm}'); X.append(uniform_filter(m, s)[j, i])
W = np.isin(V, (17, 21, 0)).astype(np.float32); jj, ii = np.indices(V.shape)
S = np.zeros((len(j), 8), np.float32)
for q in range(len(j)):
    a, b = slice(max(j[q] - 107, 0), j[q] + 108), slice(max(i[q] - 107, 0), i[q] + 108); dy, dx = jj[a, b] - j[q], ii[a, b] - i[q]; r = np.hypot(dy, dx); d = np.round((np.degrees(np.arctan2(dx, dy)) % 360) / 45).astype(int) % 8; w = W[a, b]
    for k in range(8): o = (r > 3) & (r <= 107) & (d == k); S[q, k] = w[o].mean() if o.any() else 0
X = np.column_stack(X + [S]); N += [f'water to the {d}' for d in ('N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW')]; ST = pd.read_csv('../rrfs/stations.csv'); np.savez('biome.npz', X=X.astype(np.float32), names=N)
for s in ('DEN', 'DFW', 'MIA', 'PHX', 'BUF', 'SEA', 'DSM'):
    k = ST.index[ST.sid.isin([s, 'K' + s])]
    if len(k): print(s, {N[c]: round(float(X[k[0], c]), 2) for c in np.argsort(-X[k[0]])[:4]})
