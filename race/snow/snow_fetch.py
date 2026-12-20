# Snow race - station data (public, Iowa Environmental Mesonet archive of NOAA data), cold season Oct-Apr, 2015-2025.
# 1) ASOS routine hourly reports: precipitation (p01i), present weather codes (wxcodes), temperature (tmpf) -> truth
# 2) NOAA GFS MOS (MAV) 18 UTC run: 6-h precip chance/amount (p06, q06), conditional chance of snow (pos) and
#    freezing rain (poz), precip type (typ), 24-h snowfall category (snw) -> opponent
# Usage: python3 snow_fetch.py asos | mos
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
    jobs = [(y, sids[i:i + 12]) for y in range(int(os.environ.get('Y0', 2014)), int(os.environ.get('Y1', 2025)) + 1) for i in range(0, len(sids), 12)]
    def run(job):
        y, g = job; fn = f'asos/{y}_{g[0]}.csv'
        if os.path.exists(fn): return
        q = '&'.join(f'station={s}' for s in g)
        t = get(f'https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?{q}&data=p01i&data=wxcodes&data=tmpf&year1={y}&month1=1&day1=1&year2={y + 1}&month2=1&day2=1'
                f'&tz=Etc/UTC&format=onlycomma&report_type=3&missing=empty')
        if t:
            d = pd.read_csv(io.StringIO(t)); m = pd.to_datetime(d.valid).dt.month
            d[(m >= 10) | (m <= 4)].to_csv(fn, index=False)
        else: print('FAIL', fn, flush=True)
    with ThreadPoolExecutor(3) as ex: list(ex.map(run, jobs))
else:
    os.makedirs('mos', exist_ok=True)
    jobs = [(s, y) for s in ST.sid for y in range(2015, 2026)]
    if os.environ.get('REV'): jobs = jobs[::-1]
    def run(job):
        s, y = job; fn = f'mos/K{s}_{y}.csv'
        if os.path.exists(fn): return
        t = get(f'https://mesonet.agron.iastate.edu/cgi-bin/request/mos.py?station=K{s}&model=GFS&sts={y}-01-01T00:00Z&ets={y}-12-31T23:59Z&format=csv')
        if t is None: print('FAIL', fn, flush=True); return
        try:
            d = pd.read_csv(io.StringIO(t)); m = pd.to_datetime(d.runtime).dt.month
            keep = [c for c in ['runtime', 'ftime', 'p06', 'q06', 'pos', 'poz', 'typ', 'snw', 'tmp', 'station'] if c in d.columns]
            d[(d.runtime.str[11:13] == '18') & ((m >= 10) | (m <= 4))][keep].to_csv(fn, index=False)
        except Exception as e:
            open(fn, 'w').write('runtime,ftime,p06,q06,pos,poz,typ,snw,tmp,station\n')
    with ThreadPoolExecutor(4) as ex: list(ex.map(run, jobs))
print('done', sys.argv[1])
