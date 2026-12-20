# Fog race - station data (public, Iowa Environmental Mesonet archive of NOAA data).
# 1) ASOS visibility reports (routine + special METARs), 384 long-running airport stations, 2015-2025  -> truth
# 2) NOAA GFS MOS (MAV) guidance from the 18 UTC run: visibility category and obstruction at 06, 09, 12 UTC next day -> opponent
# Usage: python3 fog_fetch.py asos | mos
import sys, os, time, io, requests, pandas as pd
from concurrent.futures import ThreadPoolExecutor
ST = pd.read_csv('stations.csv'); S = requests.Session()
def get(url):
    for a in range(5):
        try:
            r = S.get(url, timeout=300)
            if r.status_code == 200: return r.text
        except Exception: pass
        time.sleep(5 * (a + 1))
    return None
if sys.argv[1] == 'asos':
    os.makedirs('asos', exist_ok=True); sids = list(ST.sid)
    jobs = [(y, sids[i:i + 12]) for y in range(int(os.environ.get('Y0', 2015)), int(os.environ.get('Y1', 2025)) + 1) for i in range(0, len(sids), 12)]
    def run(job):
        y, g = job; fn = f'asos/{y}_{g[0]}.csv'
        if os.path.exists(fn): return
        q = '&'.join(f'station={s}' for s in g)
        t = get(f'https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?{q}&data=vsby&year1={y}&month1=1&day1=1&year2={y + 1}&month2=1&day2=1'
                f'&tz=Etc/UTC&format=onlycomma&report_type=3&report_type=4&missing=empty')
        if t: open(fn, 'w').write(t)
        else: print('FAIL', fn, flush=True)
    with ThreadPoolExecutor(3) as ex: list(ex.map(run, jobs))
else:
    os.makedirs('mos', exist_ok=True)
    jobs = [(s, y) for s in ST.sid for y in range(2015, 2026)]
    def run(job):
        s, y = job; fn = f'mos/K{s}_{y}.csv'
        if os.path.exists(fn): return
        t = get(f'https://mesonet.agron.iastate.edu/cgi-bin/request/mos.py?station=K{s}&model=GFS&sts={y}-01-01T00:00Z&ets={y}-12-31T23:59Z&format=csv')
        if t is None: print('FAIL', fn, flush=True); return
        try:
            d = pd.read_csv(io.StringIO(t))
            d = d[d.runtime.str[11:13] == '18'][['runtime', 'ftime', 'vis', 'obv', 'cig', 'tmp', 'dpt', 'wsp', 'cld', 'station']]
            d.to_csv(fn, index=False)
        except Exception as e:
            open(fn, 'w').write('runtime,ftime,vis,obv,cig,tmp,dpt,wsp,cld,station\n')
    with ThreadPoolExecutor(4) as ex: list(ex.map(run, jobs))
print('done', sys.argv[1])
