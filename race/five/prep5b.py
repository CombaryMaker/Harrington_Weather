# Heat version 2 - gathers this morning's station reports (asos_m/, see fetch5b.py) into morning.npz (day x station, 2015-2025).
import numpy as np, pandas as pd, glob
ST = pd.read_csv('stations.csv'); NS = len(ST); sidx = {s: i for i, s in enumerate(ST.sid)}
M0 = pd.Timestamp('2015-01-01'); MD = (pd.Timestamp('2025-12-31') - M0).days + 1
V = ['n_m', 't_last', 'td_last', 'kt_last', 'dir_last', 'td_mmax', 'td_mmin', 't_mmin', 'last_hour']
T = {v: np.full((MD, NS), np.nan, np.float32) for v in V}; nf = 0
for f in sorted(glob.glob('asos_m/*.csv')):
    A = pd.read_csv(f)
    if A.empty: continue
    j = A.station.map(sidx); k = (pd.to_datetime(A.day) - M0).dt.days
    ok = j.notna() & (k >= 0) & (k < MD); j = j[ok].astype(int).values; k = k[ok].values
    for v in V: T[v][k, j] = pd.to_numeric(A[v][ok], errors='coerce').values.astype(np.float32)
    nf += 1
np.savez_compressed('morning.npz', **T)
print('morning files', nf, '| station-mornings', int(np.isfinite(T['td_last']).sum()), '| last report after 11 UTC in', round(float((T['last_hour'] >= 11).sum() / np.isfinite(T['last_hour']).sum()), 3), 'of them')
