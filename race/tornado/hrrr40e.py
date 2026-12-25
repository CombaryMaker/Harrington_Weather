# NOAA HRRR as a time-lagged ensemble (runs of 00, 06 and 11 UTC), pooled from 3 km to 13 x 13 blocks (39 km). Michael Hugh Harrington. Patent Pending. Measured model outputs only.
# hourly storm rotation 15-06 UTC of each run (block maximum); environment at 18, 21, 00, 03 UTC of the 11 UTC run (block mean; 06 UTC run if missing). Usage: python3 hrrr40.py K N FIRST LAST -> h40/YYYYMMDD.npz
import sys, os, time, datetime as dtm, numpy as np, requests, eccodes; from concurrent.futures import ThreadPoolExecutor
K, N = int(sys.argv[1]), int(sys.argv[2]); A, B = (dtm.date.fromisoformat(x) for x in sys.argv[3:5]); S = requests.Session(); S.mount('https://', requests.adapters.HTTPAdapter(pool_connections=40, pool_maxsize=40)); os.makedirs('h40', exist_ok=True)
def get(u, a=None, b=''):
    for k in range(5):
        try:
            r = S.get(u, headers={} if a is None else {'Range': f'bytes={a}-{b}'}, timeout=60)
            if r.status_code == 404: return None
            r.raise_for_status(); return r.content
        except Exception: time.sleep(1.5 * (k + 1))
def dec(m):
    g = eccodes.codes_new_from_message(m); v = eccodes.codes_get_values(g).astype(np.float32); eccodes.codes_release(g); v = v.reshape(1059, 1799)[:1053, :1794]; v[(v > 1e19) | (v < -1e19)] = 0; return v.reshape(81, 13, 138, 13)
ENV = [('CAPE', '90-0 mb'), ('CIN', '90-0 mb'), ('CAPE', '180-0 mb'), ('HLCY', '1000-0 m'), ('HLCY', '3000-0 m'), ('VUCSH', '0-6000 m'), ('VVCSH', '0-6000 m'), ('VUCSH', '0-1000 m'), ('VVCSH', '0-1000 m'), ('HGT', 'level of adiabatic'), ('DPT', '2 m above'), ('TMP', '2 m above')]
UH = [('MXUPHL', '5000-2000'), ('MXUPHL', '3000-0')]
def pick(u, W, how):
    i = get(u + '.idx'); out = [None] * len(W)
    if i is None: return out
    L = [x.split(':') for x in i.decode().strip().split('\n')]
    for q, (n, lv) in enumerate(W):
        k = [k for k, x in enumerate(L) if len(x) > 5 and x[3] == n and x[4].startswith(lv)]
        if not k: continue
        m = get(u, int(L[k[0]][1]), int(L[k[0] + 1][1]) - 1 if k[0] + 1 < len(L) else '')
        try: v = dec(m)
        except Exception: continue
        out[q] = v.max((1, 3)) if how == 'max' else np.stack([v.mean((1, 3)), v.max((1, 3)) if n in ('CAPE', 'HLCY') else v.min((1, 3))])
    return out
def url(d, run, vh): return f'https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{d:%Y%m%d}/conus/hrrr.t{run:02d}z.wrfsfcf{vh - run:02d}.grib2'     # vh = hours after 00 UTC of day d
ex = ThreadPoolExecutor(14); D = [dtm.date.fromisoformat(x) for x in open('days2.txt').read().split()][K::N]; t0 = time.time(); n = 0
for d in D:
    f = f'h40/{d:%Y%m%d}.npz'
    if os.path.exists(f): continue
    HU = list(range(15, 31)); Z = [(r, h) for r in (0, 6, 11) for h in HU if h - r <= (18 if r == 11 else 36)]
    R = list(ex.map(lambda a: pick(url(d, *a), UH, 'max'), Z)); u = np.full((3, 16, 2, 81, 138), np.nan, np.float32)
    for (r, h), v in zip(Z, R):
        for q in range(2):
            if v[q] is not None: u[(0, 6, 11).index(r), h - 15, q] = v[q]
    e = np.full((4, len(ENV), 2, 81, 138), np.nan, np.float32)
    def env(j):
        h = (18, 21, 24, 27)[j]; v = pick(url(d, 11, h), ENV, 'mean')
        if all(x is None for x in v): v = pick(url(d, 6, h), ENV, 'mean')
        return v
    for j, v in enumerate(ex.map(env, range(4))):
        for q in range(len(ENV)):
            if v[q] is not None: e[j, q] = v[q]
    np.savez_compressed(f + '.t.npz', u=np.round(np.nan_to_num(u, nan=-1) * 4).clip(-4, 32000).astype(np.int16), e=e.astype(np.float16)); os.replace(f + '.t.npz', f); n += 1
    if n % 25 == 1: print(d, n, 'of', len(D), round(time.time() - t0), 's', flush=True)
print('done', flush=True)
