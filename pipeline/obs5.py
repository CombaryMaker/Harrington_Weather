# Harrington Weather - the stations' own reports for the station-report line of the five newer forecasts.
# Design: Michael Hugh Harrington. Patent Pending. Measured values only.
# For forecast day d the races use the rows dated d-1 and d-2 (afternoon 18-00 UTC, the evening 00-06 UTC after it and the
# night 06-12 UTC after it), all of them reported before NOAA's HRRR run of day d is complete.
# Usage: python obs5.py <YYYY-MM-DD>               downloads the reports (public NOAA ASOS data, Iowa Environmental Mesonet)
#        python obs5.py <YYYY-MM-DD> <truth.npz>   takes the same rows from a race's truth file instead (for the freeze check)
# Writes obs_<YYYYMMDD>.npz: one array per value, rows = days d-2, d-1, d, columns = the stations of stations.csv.
# The reports are reduced to one row per station and day by the race's own code (race/five/fetch5.py), unedited.
# For the heat forecast: NBACK=<n> keeps the rows d-n ... d (its lines look back a week), and MORNING=1 also writes
# morning_<YYYYMMDD>.npz, this morning's reports (06-12 UTC) for days d-1 and d, reduced by race/five/fetch5b.py
# (with a truth file given, a third argument names the race's morning.npz to take them from).
import sys, os, io, time, datetime as dtm
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from patch5 import text, cut, FIVE
sys.path.insert(0, FIVE)
from wxcalc import heat_index, wind_chill
V = ['n_pm', 'n_pm_t', 'himax', 'tmax', 'tdmax', 'ts', 'n_ev', 'fz', 'n_ng', 'wcmin', 'tmin']
VM = ['n_m', 't_last', 'td_last', 'kt_last', 'dir_last', 'td_mmax', 'td_mmin', 't_mmin', 'last_hour']
day = dtm.date.fromisoformat(sys.argv[1]); ST = pd.read_csv('stations.csv'); NS = len(ST); sidx = {s: i for i, s in enumerate(ST.sid)}
NB = int(os.environ.get('NBACK', 2)); MORNING = os.environ.get('MORNING') == '1'
out_file = f'obs_{day:%Y%m%d}.npz'; morning_file = f'morning_{day:%Y%m%d}.npz'
if len(sys.argv) > 2:
    TR = np.load(sys.argv[2]); k = (day - dtm.date(2005, 1, 1)).days
    np.savez(out_file, **{v: TR[v][k - NB:k + 1] for v in V}); print('station reports taken from', sys.argv[2], 'for', day)
    if MORNING:
        MO = np.load(sys.argv[3]); k = (day - dtm.date(2015, 1, 1)).days
        np.savez(morning_file, **{v: MO[v][k - 1:k + 1] for v in VM}); print('morning reports taken from', sys.argv[3])
    sys.exit()
import requests
REDUCE = '\n'.join(l[8:] for l in cut(text('fetch5.py'), '        A = pd.read_csv(io.StringIO(t)', '        out = pm.join(').split('\n'))   # the race's own reduction
REDUCE_M = '\n'.join(l[4:] for l in cut(text('fetch5b.py'), '    A = pd.read_csv(io.StringIO(t)', '                                             last_hour=').split('\n'))
S = requests.Session(); d0 = day - dtm.timedelta(days=NB); d1 = day + dtm.timedelta(days=1); sids = list(ST.sid)
def get(url):
    for a in range(4):
        try:
            r = S.get(url, timeout=120)
            if r.status_code == 200: return r.text
        except Exception: pass
        time.sleep(5 * (a + 1))
    return None
T = {v: np.full((NB + 1, NS), np.nan, np.float32) for v in V}; D0 = pd.Timestamp(d0); got = 0
TM = {v: np.full((2, NS), np.nan, np.float32) for v in VM}; DM = pd.Timestamp(day - dtm.timedelta(days=1))
for i in range(0, len(sids), 12):                                 # twelve stations per request, one request at a time
    q = '&'.join(f'station={s}' for s in sids[i:i + 12])
    t = get(f'https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?{q}&data=tmpf&data=dwpf&data=sknt&data=wxcodes' + ('&data=drct' if MORNING else '') +
            f'&year1={d0.year}&month1={d0.month}&day1={d0.day}&year2={d1.year}&month2={d1.month}&day2={d1.day}'
            f'&tz=Etc/UTC&format=onlycomma&report_type=3&report_type=4&missing=empty')
    if not t or not t.startswith('station') or t.count('\n') < 2: continue
    g = dict(t=t, pd=pd, np=np, io=io, heat_index=heat_index, wind_chill=wind_chill); exec(REDUCE, g)
    A = pd.read_csv(io.StringIO(g['out'].to_csv(index=False)))    # the same round trip through a csv file as in the race
    if A.empty: continue
    j = A.station.map(sidx); k = (pd.to_datetime(A.day) - D0).dt.days
    ok = j.notna() & (k >= 0) & (k <= NB); j = j[ok].astype(int).values; k = k[ok].values
    for v in V: T[v][k, j] = pd.to_numeric(A[v][ok].replace({True: 1.0, False: 0.0, 'True': 1.0, 'False': 0.0}), errors='coerce').values.astype(np.float32)
    if MORNING:
        g = dict(t=t, pd=pd, np=np, io=io); exec(REDUCE_M, g)
        A = pd.read_csv(io.StringIO(g['out'].to_csv(index=False)))
        if not A.empty:
            j = A.station.map(sidx); k = (pd.to_datetime(A.day) - DM).dt.days
            ok = j.notna() & (k >= 0) & (k < 2); j = j[ok].astype(int).values; k = k[ok].values
            for v in VM: TM[v][k, j] = pd.to_numeric(A[v][ok], errors='coerce').values.astype(np.float32)
    got += 1; time.sleep(0.5)
np.savez(out_file, **T)
if MORNING: np.savez(morning_file, **TM)
print('station reports', day, '| requests answered', got, 'of', (len(sids) + 11) // 12, '| stations with yesterday-afternoon reports', int(np.isfinite(T['tmax'][NB - 1]).sum()),
      '| with this-morning reports', int(np.isfinite(T['tmin'][NB - 1]).sum()))
