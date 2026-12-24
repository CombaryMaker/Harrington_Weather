import os, time, io, requests, pandas as pd; from concurrent.futures import ThreadPoolExecutor
S = requests.Session(); os.makedirs('lav', exist_ok=True); ST = pd.read_csv('stations.csv'); t0 = time.time(); N = [0]
def job(a):
    s, y = a; f = f'lav/K{s}_{y}.csv.gz'
    if os.path.exists(f): return
    for k in range(6):
        try:
            r = S.get(f'https://mesonet.agron.iastate.edu/cgi-bin/request/mos.py?station=K{s}&model=LAV&sts={y}-01-01T00:00Z&ets={y}-12-31T23:59Z&format=csv', timeout=300)
            if r.status_code == 200: break
        except Exception: pass
        time.sleep(4 * (k + 1))
    else: print('FAIL', s, y, flush=True); return
    if not r.text.startswith('runtime'): open(f[:-3] + '.none', 'w'); return
    d = pd.read_csv(io.StringIO(r.text), low_memory=False); d = d[d.runtime.str[11:13].isin(['12', '18'])].drop(columns=['model', 'station']); d.to_csv(f + '.tmp', index=False, compression='gzip'); os.replace(f + '.tmp', f); N[0] += 1
    if N[0] % 100 == 1: print(N[0], round(time.time() - t0), 's', flush=True)
with ThreadPoolExecutor(6) as ex: list(ex.map(job, [(s, y) for y in (2025, 2024, 2023, 2022, 2021) for s in ST.sid]))
print('done', flush=True)
