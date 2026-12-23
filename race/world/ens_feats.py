# ECMWF ensemble at the 384 stations, four sizes (grid point, 3x3, 5x5, 9x9 points of 0.25 degree). Usage: python3 ens_feats.py <lead>   -> feat_<lead>.npz
import numpy as np, pandas as pd, glob, sys, datetime as dtm
from scipy.ndimage import uniform_filter
L = int(sys.argv[1]); ST = pd.read_csv('../rrfs/stations.csv'); la, lo = np.arange(24, 50.01, .25), np.arange(-126, -65.99, .25)
j = np.clip(np.round((ST.lat.values - 24) / .25).astype(int), 0, 104); i = np.clip(np.round((ST.lon.values + 126) / .25).astype(int), 0, 240); D = []; F = []
for f in sorted(glob.glob(f'ens/*_{L}.npz')):
    z = np.load(f); n = z['na_n'] / float(z['members'] if 'members' in z.files else 50); a = [*n, *np.log1p(z['na_m'] / 100.0)]; a += [z['na_s'] / 50.0, z['na_t'] / 100.0] if 'na_s' in z.files else [np.zeros(n.shape[1:]), np.full(n.shape[1:], np.nan)]
    F.append(np.concatenate([np.stack([(uniform_filter(np.asarray(v, np.float32), q) if q > 1 else np.asarray(v, np.float32))[j, i] for v in a], 1) for q in (1, 3, 5, 9)], 1).astype(np.float32)); D.append(dtm.datetime.strptime(f.split('/')[1][:8], '%Y%m%d').date().toordinal())
np.savez(f'feat_{L}.npz', date=np.array(D), F=np.array(F)); print(L, np.array(F).shape)
