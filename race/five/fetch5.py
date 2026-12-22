# Heat / humidity / thunderstorm / cold / freezing-rain races - station data (public, Iowa Environmental Mesonet archive of
# NOAA data). Design: Michael Hugh Harrington. Patent Pending. Measured values only.
# 1) ASOS airport reports (routine + special), 384 long-running stations, 2005-2025 -> truth and 2005-2014 climatology.
#    Each download is reduced at once to one row per station and day:
#      afternoon 18-00 UTC : highest heat index, temperature and dew point; thunder reported (TS in present weather,
#                            including in the vicinity); number of reports
#      evening   00-06 UTC : freezing rain or freezing drizzle reported (FZRA / FZDZ); number of reports
#      night     06-12 UTC : lowest wind chill and temperature; number of reports
#    Evening and night rows carry the date of the afternoon before (the day NOAA's 18 UTC run was made).
# 2) NOAA GFS MOS (MAV): 12 UTC cycle (May-Sep) and 18 UTC cycle (Oct-Apr), first 24 hours -> opponent.
# Usage: python3 fetch5.py asos | mos        (THREADS=n, REV=1 for a second worker going backwards)
import sys, os, time, io, requests, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
from wxcalc import heat_index, wind_chill
ST = pd.read_csv('stations.csv'); S = requests.Session(); TH = int(os.environ.get('THREADS', 2))
def get(url):
    for a in range(8):
        try:
            r = S.get(url, timeout=600)
            if r.status_code == 200: return r.text
        except Exception: pass
        time.sleep(8 * (a + 1))
    return None
if sys.argv[1] == 'asos':
    os.makedirs('asos', exist_ok=True); sids = list(ST.sid)
    jobs = [(y, sids[i:i + 12]) for y in range(int(os.environ.get('Y0', 2005)), int(os.environ.get('Y1', 2025)) + 1) for i in range(0, len(sids), 12)]
    if os.environ.get('REV'): jobs = jobs[::-1]
    def run(job):
        y, g = job; fn = f'asos/{y}_{g[0]}.csv'
        if os.path.exists(fn): return
        q = '&'.join(f'station={s}' for s in g)
        t = get(f'https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?{q}&data=tmpf&data=dwpf&data=sknt&data=wxcodes'
                f'&year1={y}&month1=1&day1=1&year2={y + 1}&month2=1&day2=1&tz=Etc/UTC&format=onlycomma&report_type=3&report_type=4&missing=empty')
        if not t or not t.startswith('station'): print('FAIL', fn, flush=True); return
        A = pd.read_csv(io.StringIO(t), low_memory=False)
        A['t'] = pd.to_datetime(A.valid) - pd.Timedelta(minutes=1); h = A.t.dt.hour
        for c in ('tmpf', 'dwpf', 'sknt'): A[c] = pd.to_numeric(A[c], errors='coerce')
        # quality checks on the reports: impossible temperatures, dew point above the temperature or above 90 F, wind over 100 kt
        A.loc[(A.tmpf < -60) | (A.tmpf > 130), 'tmpf'] = np.nan
        A.loc[(A.dwpf > A.tmpf + 1) | (A.dwpf > 90) | (A.dwpf < -80) | A.tmpf.isna(), 'dwpf'] = np.nan
        A.loc[(A.sknt < 0) | (A.sknt > 100), 'sknt'] = np.nan
        wx = A.wxcodes.fillna('').astype(str)
        A['ts'] = wx.str.contains('TS'); A['fz'] = wx.str.contains('FZRA|FZDZ')
        A['hi'] = heat_index(A.tmpf.values, A.dwpf.values); A['wc'] = wind_chill(A.tmpf.values, A.sknt.values * 1.15078)
        pm = A[h >= 18].assign(day=lambda d: d.t.dt.date).groupby(['station', 'day']).agg(
            n_pm=('tmpf', 'size'), n_pm_t=('hi', 'count'), himax=('hi', 'max'), tmax=('tmpf', 'max'), tdmax=('dwpf', 'max'), ts=('ts', 'max'))
        ev = A[h < 6].assign(day=lambda d: (d.t - pd.Timedelta(days=1)).dt.date).groupby(['station', 'day']).agg(n_ev=('tmpf', 'size'), fz=('fz', 'max'))
        ng = A[(h >= 6) & (h < 12)].assign(day=lambda d: (d.t - pd.Timedelta(days=1)).dt.date).groupby(['station', 'day']).agg(
            n_ng=('wc', 'count'), wcmin=('wc', 'min'), tmin=('tmpf', 'min'))
        out = pm.join(ev, how='outer').join(ng, how='outer').reset_index()
        out.to_csv(fn + '.tmp', index=False); os.replace(fn + '.tmp', fn)
    with ThreadPoolExecutor(TH) as ex: list(ex.map(run, jobs))
else:
    os.makedirs('mos', exist_ok=True)
    jobs = [(s, y) for s in ST.sid for y in range(2015, 2026)]
    if os.environ.get('REV'): jobs = jobs[::-1]
    KEEP = ['runtime', 'ftime', 'n_x', 'tmp', 'dpt', 'cld', 'wdr', 'wsp', 'p06', 'q06', 't06_1', 't06_2', 'pos', 'poz', 'typ', 'snw', 'station']
    def run(job):
        s, y = job; fn = f'mos/K{s}_{y}.csv'
        if os.path.exists(fn): return
        t = get(f'https://mesonet.agron.iastate.edu/cgi-bin/request/mos.py?station=K{s}&model=GFS&sts={y}-01-01T00:00Z&ets={y}-12-31T23:59Z&format=csv')
        if t is None: print('FAIL', fn, flush=True); return
        try:
            d = pd.read_csv(io.StringIO(t), low_memory=False)
            rt = pd.to_datetime(d.runtime); m = rt.dt.month; hr = rt.dt.hour
            lead = (pd.to_datetime(d.ftime) - rt).dt.total_seconds() / 3600
            sel = (((hr == 12) & (m >= 5) & (m <= 9)) | ((hr == 18) & ((m >= 10) | (m <= 4)))) & (lead <= 24)
            for c in KEEP:
                if c not in d.columns: d[c] = np.nan
            d[sel][KEEP].to_csv(fn + '.tmp', index=False); os.replace(fn + '.tmp', fn)
        except Exception as e:
            open(fn, 'w').write(','.join(KEEP) + '\n')
    with ThreadPoolExecutor(TH) as ex: list(ex.map(run, jobs))
print('done', sys.argv[1])
