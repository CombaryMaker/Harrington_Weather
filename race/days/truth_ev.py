# rain and snow of every evening 00-06 UTC at the stations, 2005-2025, from the routine airport reports (same rules as days 1 to 3)
import numpy as np, pandas as pd, glob, re, datetime as dtm
ST = pd.read_csv('stations.csv'); sidx = {s: i for i, s in enumerate(ST.sid)}; T0 = pd.Timestamp('2005-01-01'); ND = (pd.Timestamp('2025-12-31') - T0).days + 1
RS = np.full((ND, len(ST)), np.nan, np.float32); SN = np.zeros((ND, len(ST)), bool); SNOW = re.compile(r'(?<!BL)(?<!DR)SN')
for f in sorted(glob.glob('../reltest/asos/*.csv')):
    A = pd.read_csv(f, usecols=['station', 'valid', 'p01i', 'wxcodes'])
    if A.empty: continue
    A['p'] = pd.to_numeric(A.p01i, errors='coerce').fillna(0.0); A['sn'] = A.wxcodes.fillna('').astype(str).str.contains(SNOW)
    sh = pd.to_datetime(A.valid) - pd.Timedelta(minutes=1); m = sh.dt.hour < 6; A = A[m]; A['k'] = ((sh[m] - pd.Timedelta(days=1)).dt.normalize() - T0).dt.days
    g = A.groupby(['station', 'k']).agg(s=('p', 'sum'), c=('p', 'size'), sn=('sn', 'max')).reset_index(); g = g[(g.c >= 5) & (g.k >= 0) & (g.k < ND) & g.station.isin(sidx)]
    j = g.station.map(sidx).values; RS[g.k.values, j] = g.s.values; SN[g.k.values, j] = g.sn.values
np.savez_compressed('truth_ev.npz', RS=RS, SN=SN); print('evenings with reports', int((~np.isnan(RS)).sum()))
