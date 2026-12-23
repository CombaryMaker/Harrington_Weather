# Station data for the two- and three-day races, from the public Iowa Environmental Mesonet (IEM) archive of NOAA data.
# Michael Hugh Harrington (Sets, Cascades, Multi-Line, multi-size Complexity). Patent Pending. Measured values only.
# License: LICENSE.txt (free for weather-related use). The tutorial with every step in words: https://michaelharrington.com/climate.html
#   asos : routine hourly airport reports 2005-2025 (precipitation, present weather), evening window 00:01-06:00 UTC kept
#   mos  : NOAA GFS MOS, 18 UTC run, leads 24 to 66 hours, 2015-2025
#   nbm  : NOAA National Blend station forecast, 19 UTC run, leads 47 to 65 hours, 2021-2025
# Usage: python3 fetch_station_data.py asos | mos | nbm      (finished files are skipped; run again until nothing prints FAIL)
import sys, os, time, io, requests, pandas as pd
from concurrent.futures import ThreadPoolExecutor
W = sys.argv[1]; assert W in ('asos', 'mos', 'nbm'); ST = pd.read_csv('stations.csv'); S = requests.Session(); os.makedirs(W, exist_ok=True)
B = 'https://mesonet.agron.iastate.edu/cgi-bin/request/'
def get(url, start):
    for a in range(5):
        try:
            r = S.get(url, timeout=300)
            if r.status_code == 200 and (W != 'asos' or r.text.startswith(start)): return r.text
        except Exception: pass
        time.sleep(5 * (a + 1))
    return None
def asos(job):
    y, g = job; fn = f'asos/{y}_{g[0]}.csv'
    if os.path.exists(fn): return
    t = get(B + 'asos.py?' + '&'.join(f'station={s}' for s in g) + f'&data=p01i&data=wxcodes&data=tmpf&year1={y}&month1=1&day1=1&year2={y + 1}&month2=1&day2=1'
            '&tz=Etc/UTC&format=onlycomma&report_type=3&missing=empty', 'station')
    if t is None: print('FAIL', fn, flush=True); return
    A = pd.read_csv(io.StringIO(t), dtype=str); u = pd.to_datetime(A.valid) - pd.Timedelta(minutes=1)
    A[u.dt.hour < 6].to_csv(fn + '.tmp', index=False); os.replace(fn + '.tmp', fn)
MODEL, HOUR, LO, HI, KEEP = ('GFS', '18', 24, 66, ['runtime', 'ftime', 'p06', 'q06', 'tmp', 'station', 'pos', 'poz', 'typ']) if W == 'mos' else ('NBS', '19', 47, 65, ['runtime', 'ftime', 'p06', 'q06', 'tmp', 'station', 'psn', 's06'])
def guidance(job):
    s, y = job; fn = f'{W}/K{s}_{y}.csv'
    if os.path.exists(fn): return
    t = get(B + f'mos.py?station=K{s}&model={MODEL}&sts={y}-01-01T00:00Z&ets={y}-12-31T23:59Z&format=csv', 'runtime')
    if t is None: print('FAIL', fn, flush=True); return
    if not t.startswith('runtime'): open(fn, 'w').write(','.join(KEEP) + '\n'); return                   # none issued for this station and year
    d = pd.read_csv(io.StringIO(t), low_memory=False); d = d[d.runtime.str[11:13] == HOUR]
    lead = ((pd.to_datetime(d.ftime) - pd.to_datetime(d.runtime)).dt.total_seconds() / 3600).round()
    d[(lead >= LO) & (lead <= HI)].reindex(columns=KEEP).to_csv(fn + '.tmp', index=False); os.replace(fn + '.tmp', fn)
sids = list(ST.sid)
jobs = [(y, sids[i:i + 12]) for y in range(2005, 2026) for i in range(0, len(sids), 12)] if W == 'asos' else [(s, y) for y in range(2015 if W == 'mos' else 2021, 2026) for s in sids]
with ThreadPoolExecutor(3) as ex: list(ex.map(asos if W == 'asos' else guidance, jobs))
print('done', W, len(jobs), 'requests', flush=True)
