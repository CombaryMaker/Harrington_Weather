# NOAA's extended station forecasts for days 4 and 5 (IEM archive): GFS extended MOS (MEX, 12 UTC run) and National Blend extended (NBE, 19 UTC run)
import os, time, io, requests, pandas as pd, sys
from concurrent.futures import ThreadPoolExecutor
ST = pd.read_csv('stations.csv'); S = requests.Session(); B = 'https://mesonet.agron.iastate.edu/cgi-bin/request/'
def get(u):
    for a in range(5):
        try:
            r = S.get(u, timeout=300)
            if r.status_code == 200: return r.text
        except Exception: pass
        time.sleep(5 * (a + 1))
def job(j):
    m, s, y = j; fn = f'/home/claude/losses/{m}far/K{s}_{y}.csv'
    if os.path.exists(fn): return
    t = get(B + f'mos.py?station=K{s}&model={m}&sts={y}-01-01T00:00Z&ets={y}-12-31T23:59Z&format=csv')
    if t is None: print('FAIL', fn, flush=True); return
    if not t.startswith('runtime'): open(fn, 'w').write('runtime,ftime\n'); return
    d = pd.read_csv(io.StringIO(t), low_memory=False); h = d.runtime.str[11:13]; d = d[h == ('12' if m == 'MEX' else '19')]
    lead = ((pd.to_datetime(d.ftime) - pd.to_datetime(d.runtime)).dt.total_seconds() / 3600).round()
    d[(lead > 126) & (lead <= 210)].to_csv(fn + '.tmp', index=False); os.replace(fn + '.tmp', fn)
os.makedirs('/home/claude/losses/NBEfar', exist_ok=True)
with ThreadPoolExecutor(3) as ex: list(ex.map(job, [(m, s, y) for y in (2022, 2021, 2023, 2024, 2025) for m in ('NBE',) for s in ST.sid]))
print('done', flush=True)
