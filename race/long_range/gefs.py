# NOAA's own ensemble (GEFS, 30 members + control) averages for snow and rain, 6 to 16 days ahead, evening 00-06 UTC, 12 UTC run, at the 384 stations, four sizes.
# Fields: 6-hour amount, 2-m temperature, share of members with snow, and the spread of amount and temperature. Usage: python3 gefs.py K N      -> gefs/YYYYMMDD.npy by run date
import sys, os, time, datetime as dtm, numpy as np, pandas as pd, requests, eccodes
from concurrent.futures import ThreadPoolExecutor
from scipy.ndimage import uniform_filter
K, N = int(sys.argv[1]), int(sys.argv[2]); S = requests.Session(); S.mount('https://', requests.adapters.HTTPAdapter(pool_connections=24, pool_maxsize=24)); ST = pd.read_csv('../rrfs/stations.csv'); LEADS = list(range(1, 17))
J, I = np.round((90 - ST.lat.values) / .5).astype(int), np.round((ST.lon.values % 360) / .5).astype(int) % 720
def get(u, a=None, b=''):
    for k in range(5):
        try:
            r = S.get(u, headers={} if a is None else {'Range': f'bytes={a}-{b}'}, timeout=90)
            if r.status_code == 404: return None
            r.raise_for_status(); return r.content
        except Exception: time.sleep(2 * (k + 1))
def one(a):
    d, l, w = a; h = 18 + 24 * (l - 1); u = f'https://noaa-gefs-pds.s3.amazonaws.com/gefs.{d:%Y%m%d}/12/atmos/pgrb2ap5/{w}.t12z.pgrb2a.0p50.f{h:03d}'; i = get(u + '.idx'); V = [('APCP', 'surface'), ('TMP', '2 m')] + ([('CSNOW', 'surface')] if w == 'geavg' else []); out = np.full((len(V), 4, len(ST)), np.nan, np.float32)
    if i is None: return out
    L = [x.split(':') for x in i.decode().strip().split('\n')]
    for q, (n, lv) in enumerate(V):
        k = [k for k, x in enumerate(L) if len(x) > 5 and x[3] == n and x[4].startswith(lv)]
        if not k: continue
        m = get(u, int(L[k[0]][1]), int(L[k[0] + 1][1]) - 1 if k[0] + 1 < len(L) else ''); g = eccodes.codes_new_from_message(m); v = eccodes.codes_get_values(g).reshape(361, 720).astype(np.float32); eccodes.codes_release(g)
        for z, s in enumerate((1, 3, 5, 9)): out[q, z] = (uniform_filter(v, s, mode=('nearest', 'wrap')) if s > 1 else v)[J, I]
    return out
if __name__ == '__main__':
    os.makedirs('gefs', exist_ok=True); D = [dtm.date(2020, 9, 24) + dtm.timedelta(k) for k in range((dtm.date(2025, 12, 31) - dtm.date(2020, 9, 24)).days + 1)]; D = [d for d in D if d.month in (9, 10, 11, 12, 1, 2, 3, 4)][::-1][K::N]; ex = ThreadPoolExecutor(12); t0 = time.time(); n = 0
    for d in D:
        f = f'gefs/{d:%Y%m%d}.npy'
        if os.path.exists(f): continue
        X = list(ex.map(one, [(d, l, w) for l in LEADS for w in ('geavg', 'gespr')])); np.save(f, np.stack([np.concatenate([X[2 * k], X[2 * k + 1]]) for k in range(len(LEADS))])); n += 1
        if n % 50 == 1: print(d, n, 'of', len(D), 'filled', round(float(np.mean([~np.isnan(x).all() for x in X])), 2), round(time.time() - t0), 's', flush=True)
    print('done', flush=True)
