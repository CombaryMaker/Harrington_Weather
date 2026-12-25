# Nadocast's public forecasts (data.nadocast.com), 00 and 12 UTC runs: tornado, significant tornado, wind, hail. Usage: python3 nado.py   -> nado/YYYYMMDD_HH_name.grib2
import requests, re, os, time, datetime as dtm; from concurrent.futures import ThreadPoolExecutor
S = requests.Session(); B = 'http://data.nadocast.com'; os.makedirs('nado', exist_ok=True); lst = {}
def get(u):
    for k in range(5):
        try:
            r = S.get(B + u, timeout=60)
            if r.status_code == 404: return None
            r.raise_for_status(); return r.content
        except Exception: time.sleep(3 * (k + 1))
def day(d):
    n = 0; p = f'/{d:%Y%m}/{d:%Y%m%d}/'
    if os.path.exists(f'nado/{d:%Y%m%d}.ok'): return 0
    for run, f0 in (('t0z', 'f12-35'), ('t12z', 'f02-23')):
        h = get(p + run + '/')
        if not h: continue
        for f in sorted(set(re.findall(r'href="([^"]+\.grib2)"', h.decode(errors='ignore')))):
            m = re.search(r'conus_(sig_tornado|tornado|wind|hail)(_abs_calib)?_\d{8}_t\d\dz_' + f0 + r'\.grib2$', f)
            if not m or (m[2] and 'tornado' not in m[1]): continue
            o = f'nado/{d:%Y%m%d}_{run}_{m[1]}{m[2] or ""}{"_m2020" if "2020_models" in f or "models" not in f else ""}.grib2'
            if not os.path.exists(o):
                b = get(f)
                if b: open(o + '.t', 'wb').write(b); os.replace(o + '.t', o); n += 1
    open(f'nado/{d:%Y%m%d}.ok', 'w').close(); return n
D = [dtm.date(2022, 4, 1) + dtm.timedelta(k) for k in range(1710)]; D = [d for d in D if d <= dtm.date(2026, 11, 30)]; t0 = time.time()
with ThreadPoolExecutor(6) as ex:
    for i, n in enumerate(ex.map(day, D)):
        if i % 50 == 0: print(D[i], i, 'of', len(D), n, round(time.time() - t0), 's', flush=True)
print('done', flush=True)
