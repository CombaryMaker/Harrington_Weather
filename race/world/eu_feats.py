# ECMWF's ensemble at the 420 European stations, same 13 columns x 4 sizes as ens_feats.py. Usage: python3 eu_feats.py <lead>
import numpy as np, pandas as pd, glob, sys, datetime as dtm
from scipy.ndimage import uniform_filter
L = int(sys.argv[1]); ST = pd.read_csv('eu_stations.csv'); g = np.load('ens_eu_grid.npz'); la, lo = g['lat'], g['lon']; j = np.abs(ST.lat.values[:, None] - la).argmin(1); i = np.abs(ST.lon.values[:, None] - lo).argmin(1); D = []; F = []
for f in sorted(glob.glob(f'ens_eu/*_{L}.npz')):
    z = np.load(f); n = z['na_n'] / float(z['members']); a = [*n, *np.log1p(z['na_m'] / 100.0)]; a += [z['na_s'] / 50.0, z['na_t'] / 100.0] if 'na_s' in z.files else [np.zeros(n.shape[1:]), np.full(n.shape[1:], np.nan)]
    F.append(np.concatenate([np.stack([(uniform_filter(np.asarray(v, np.float32), q) if q > 1 else np.asarray(v, np.float32))[j, i] for v in a], 1) for q in (1, 3, 5, 9)], 1).astype(np.float32)); D.append(dtm.datetime.strptime(f.split('/')[1][:8], '%Y%m%d').date().toordinal())
np.savez(f'eufeat_{L}.npz', date=np.array(D), F=np.array(F)); print(L, np.array(F).shape)
