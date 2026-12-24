# National Blend station forecasts -> arrays [day D, station, valid time, field]. Usage: python3 parse.py
import glob, numpy as np, pandas as pd, datetime as dtm
ST = pd.read_csv('stations.csv'); ix = {s: i for i, s in enumerate(ST.sid)}; D0 = pd.Timestamp('2021-01-01'); ND = 1826; F = 'tmp dpt wsp gst p06 q06 t03 t06_1 t06_2 pzr psn ppl pra s06 i06 vis cig txn xnd tsd dsd'.split()
SETS = {'pm': (13, 0, (18, 21, 24)), 'ev': (19, 0, (24, 27, 30, 33, 36)), 'd2': (19, 1, (24, 27, 30, 33, 36))}          # run hour, days before D, valid hours counted from 00 UTC of D
A = {k: np.full((ND, len(ST), len(v[2]), len(F)), np.nan, np.float32) for k, v in SETS.items()}; files = sorted(glob.glob('nbs/*.csv.gz'))
for f in files:
    s = ix[f.split('/')[1][1:].split('_')[0]]; d = pd.read_csv(f)
    if len(d) == 0: continue
    r, t = pd.to_datetime(d.runtime), pd.to_datetime(d.ftime); X = d[F].apply(pd.to_numeric, errors='coerce').values.astype(np.float32); rd = (r.dt.normalize() - D0).dt.days.values; rh = r.dt.hour.values; th = ((t - D0).dt.total_seconds() / 3600).values.astype(int)
    for k, (h, b, V) in SETS.items():
        day = rd + b
        for q, v in enumerate(V): m = (rh == h) & (th == 24 * day + v) & (day >= 0) & (day < ND); A[k][day[m], s, q] = X[m]
np.savez('nbs.npz', fields=np.array(F), **A); print(len(files), 'files', {k: round(float(np.isfinite(v[..., 0]).mean()), 3) for k, v in A.items()})
for k in A: print(k, {n: [round(float(np.isfinite(A[k][..., q, i]).mean()), 2) for q in range(A[k].shape[2])] for i, n in enumerate(F)})
