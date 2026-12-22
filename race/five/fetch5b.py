# Heat version 2 - this morning's station reports (public, Iowa Environmental Mesonet archive of NOAA ASOS reports), 2015-2025.
# One row per station and day d from the reports made 06:00-12:00 UTC on day d (all are in before the 12 UTC HRRR run is
# complete, about 13:15 UTC): the last report's temperature, dew point and wind, and the highest and lowest dew point.
# Usage: python3 fetch5b.py      (THREADS=n)
import os, time, io, requests, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
ST = pd.read_csv('stations.csv'); S = requests.Session(); TH = int(os.environ.get('THREADS', 3))
def get(url):
    for a in range(8):
        try:
            r = S.get(url, timeout=600)
            if r.status_code == 200: return r.text
        except Exception: pass
        time.sleep(8 * (a + 1))
    return None
os.makedirs('asos_m', exist_ok=True); sids = list(ST.sid)
jobs = [(y, sids[i:i + 12]) for y in range(2015, 2026) for i in range(0, len(sids), 12)]
def run(job):
    y, g = job; fn = f'asos_m/{y}_{g[0]}.csv'
    if os.path.exists(fn): return
    q = '&'.join(f'station={s}' for s in g)
    t = get(f'https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?{q}&data=tmpf&data=dwpf&data=sknt&data=drct'
            f'&year1={y}&month1=4&day1=20&year2={y}&month2=10&day2=2&tz=Etc/UTC&format=onlycomma&report_type=3&report_type=4&missing=empty')
    if not t or not t.startswith('station'): print('FAIL', fn, flush=True); return
    A = pd.read_csv(io.StringIO(t), low_memory=False)
    A['t'] = pd.to_datetime(A.valid) - pd.Timedelta(minutes=1); h = A.t.dt.hour
    for c in ('tmpf', 'dwpf', 'sknt', 'drct'): A[c] = pd.to_numeric(A[c], errors='coerce')
    A.loc[(A.tmpf < -60) | (A.tmpf > 130), 'tmpf'] = np.nan
    A.loc[(A.dwpf > A.tmpf + 1) | (A.dwpf > 90) | (A.dwpf < -80) | A.tmpf.isna(), 'dwpf'] = np.nan
    A.loc[(A.sknt < 0) | (A.sknt > 100), 'sknt'] = np.nan
    M = A[(h >= 6) & (h < 12) & A.dwpf.notna()].assign(day=lambda d: d.t.dt.date).sort_values('t')
    out = M.groupby(['station', 'day']).agg(n_m=('tmpf', 'size'), t_last=('tmpf', 'last'), td_last=('dwpf', 'last'), kt_last=('sknt', 'last'),
                                             dir_last=('drct', 'last'), td_mmax=('dwpf', 'max'), td_mmin=('dwpf', 'min'), t_mmin=('tmpf', 'min'),
                                             last_hour=('t', lambda x: x.iloc[-1].hour + x.iloc[-1].minute / 60)).reset_index()
    out.to_csv(fn + '.tmp', index=False); os.replace(fn + '.tmp', fn)
with ThreadPoolExecutor(TH) as ex: list(ex.map(run, jobs))
print('done morning reports')
