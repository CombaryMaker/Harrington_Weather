# Heat / humidity / thunderstorm / cold / freezing-rain races - gathers the downloaded station files into arrays once.
# truth.npz     : per day (2005-2025) and station, from asos/ (see fetch5.py)
# mos_pm.npz    : NOAA GFS MOS 12 UTC cycle, 18 / 21 / 00 UTC (leads 6, 9, 12)            - May-September
# mos_night.npz : NOAA GFS MOS 18 UTC cycle, 00 / 03 / 06 / 09 / 12 UTC (leads 6 ... 18)  - October-April
import numpy as np, pandas as pd, glob, os, time, datetime as dtm
t0 = time.time()
ST = pd.read_csv('stations.csv'); NS = len(ST); sidx = {s: i for i, s in enumerate(ST.sid)}
# ---------- truth ----------
D0 = pd.Timestamp('2005-01-01'); ND = (pd.Timestamp('2025-12-31') - D0).days + 1
V = ['n_pm', 'n_pm_t', 'himax', 'tmax', 'tdmax', 'ts', 'n_ev', 'fz', 'n_ng', 'wcmin', 'tmin']
T = {v: np.full((ND, NS), np.nan, np.float32) for v in V}; nf = 0
for f in sorted(glob.glob('asos/*.csv')):
    A = pd.read_csv(f)
    if A.empty: continue
    j = A.station.map(sidx); k = (pd.to_datetime(A.day) - D0).dt.days
    ok = j.notna() & (k >= 0) & (k < ND); j = j[ok].astype(int).values; k = k[ok].values
    for v in V: T[v][k, j] = pd.to_numeric(A[v][ok].replace({True: 1.0, False: 0.0, 'True': 1.0, 'False': 0.0}), errors='coerce').values.astype(np.float32)
    nf += 1
np.savez_compressed('truth.npz', **T)
print('truth files', nf, 'station-days with afternoon data', int((T['n_pm'] > 0).sum()), round(time.time() - t0), 's', flush=True)
# ---------- MOS ----------
M0 = pd.Timestamp('2015-01-01'); MD = (pd.Timestamp('2025-12-31') - M0).days + 1
def arr(*lead): return np.full((len(lead), MD, NS) if lead else (MD, NS), np.nan, np.float32)
PL = (6, 9, 12); NL = (6, 9, 12, 15, 18)
pm = dict(tmp=arr(*PL), dpt=arr(*PL), wsp=arr(*PL), t06=arr(), t06s=arr(), p06=arr(), nx=arr())
nt = dict(tmp=arr(*NL), dpt=arr(*NL), wsp=arr(*NL), p06=arr(), q06=arr(), poz=arr(6, 9, 12), pos=arr(6, 9, 12), isz=arr(6, 9, 12), nx=arr())
nf = 0
for f in sorted(glob.glob('mos/K*_*.csv')):
    s = os.path.basename(f)[1:].split('_')[0]
    if s not in sidx: continue
    try: A = pd.read_csv(f, low_memory=False)
    except Exception: continue
    if A.empty: continue
    j = sidx[s]; rt = pd.to_datetime(A.runtime); lead = ((pd.to_datetime(A.ftime) - rt).dt.total_seconds() / 3600).round().astype(int).values
    day = (rt.dt.normalize() - M0).dt.days.values; hr = rt.dt.hour.values
    num = {c: pd.to_numeric(A[c], errors='coerce').values.astype(np.float32) for c in ('n_x', 'tmp', 'dpt', 'wsp', 'p06', 'q06', 't06_1', 't06_2', 'pos', 'poz')}
    for c in ('n_x', 'tmp', 'dpt', 'wsp'): num[c][np.abs(num[c]) >= 900] = np.nan
    isz = A.typ.fillna('').astype(str).str.strip().eq('Z').values.astype(np.float32)
    has_typ = A.typ.notna().values
    for a, L in enumerate(PL):
        m = (hr == 12) & (lead == L)
        for c in ('tmp', 'dpt', 'wsp'): pm[c][a, day[m], j] = num[c][m]
    m = (hr == 12) & (lead == 12)
    pm['t06'][day[m], j] = num['t06_1'][m]; pm['t06s'][day[m], j] = num['t06_2'][m]; pm['p06'][day[m], j] = num['p06'][m]; pm['nx'][day[m], j] = num['n_x'][m]
    for a, L in enumerate(NL):
        m = (hr == 18) & (lead == L)
        for c in ('tmp', 'dpt', 'wsp'): nt[c][a, day[m], j] = num[c][m]
        if L <= 12:
            nt['poz'][a, day[m], j] = num['poz'][m]; nt['pos'][a, day[m], j] = num['pos'][m]
            nt['isz'][a, day[m], j] = np.where(has_typ[m], isz[m], np.nan)
    m = (hr == 18) & (lead == 12); nt['p06'][day[m], j] = num['p06'][m]; nt['q06'][day[m], j] = num['q06'][m]
    m = (hr == 18) & (lead == 18); nt['nx'][day[m], j] = num['n_x'][m]
    nf += 1
np.savez_compressed('mos_pm.npz', **pm); np.savez_compressed('mos_night.npz', **nt)
print('MOS files', nf, '| 12 UTC station-days', int(np.isfinite(pm['tmp'][1]).sum()), '| 18 UTC station-nights', int(np.isfinite(nt['tmp'][2]).sum()), round(time.time() - t0), 's')
