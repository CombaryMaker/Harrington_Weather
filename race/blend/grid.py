# National Blend map data (13 UTC run) for the hail and severe-wind areas: chance of thunderstorms, 10 m gust, CAPE. Largest and average value per 2.5-degree area, largest per 0.5-degree square.
# Usage: python3 grid.py K N -> bg/YYYYMMDD.npz.  Michael Hugh Harrington. Measured model outputs only.
import sys, os, time, datetime as dtm, numpy as np, requests, eccodes; from concurrent.futures import ThreadPoolExecutor
K, N = int(sys.argv[1]), int(sys.argv[2]); S = requests.Session(); S.mount('https://', requests.adapters.HTTPAdapter(pool_connections=12, pool_maxsize=12)); os.makedirs('bg', exist_ok=True)
W = [('TSTM', 5, '2-5 hour'), ('TSTM', 11, '5-11 hour'), ('TSTM', 17, '11-17 hour'), ('TSTM', 23, '17-23 hour'), ('GUST', 8, '8 hour'), ('GUST', 11, '11 hour'), ('GUST', 14, '14 hour'), ('CAPE', 8, '8 hour'), ('CAPE', 11, '11 hour')]
def get(u, h=None):
    for k in range(5):
        try:
            r = S.get(u, headers=h or {}, timeout=90)
            if r.status_code == 404: return None
            r.raise_for_status(); return r.content
        except Exception: time.sleep(2 * (k + 1))
def msg(a):
    d, (n, h, t), idx = a; u = f'https://noaa-nbm-grib2-pds.s3.amazonaws.com/blend.{d:%Y%m%d}/13/core/blend.t13z.core.f{h:03d}.co.grib2'; L = idx.get(h)
    if L is None: return None
    for i, x in enumerate(L):
        if x[3] == n and x[5].startswith(t) and 'std' not in ''.join(x[6:]) and (n != 'GUST' or x[4].startswith('10 m')) and (n != 'CAPE' or x[4] == 'surface'): return get(u, {'Range': f'bytes={x[1]}-{int(L[i + 1][1]) - 1 if i + 1 < len(L) else ""}'})
def index(a): d, h = a; t = get(f'https://noaa-nbm-grib2-pds.s3.amazonaws.com/blend.{d:%Y%m%d}/13/core/blend.t13z.core.f{h:03d}.co.grib2.idx'); return h, None if t is None else [x.split(':') for x in t.decode().strip().split('\n')]
G = None
def dec(m):
    global G
    g = eccodes.codes_new_from_message(m)
    if G is None:
        la, lo = eccodes.codes_get_array(g, 'latitudes'), eccodes.codes_get_array(g, 'longitudes') % 360; G = []
        for st, ny, nx in ((2.5, 15, 27), (0.5, 71, 131)):
            y, x = np.round((55.0 - la) / st).astype(int), np.round((lo - 235.0) / st).astype(int); ok = (y >= 0) & (y < ny) & (x >= 0) & (x < nx); c = np.where(ok, y * nx + x, -1); o = np.argsort(c, kind='stable'); o = o[c[o] >= 0]; cs = c[o]; s = np.r_[0, np.nonzero(np.diff(cs))[0] + 1]; G.append((o, s, cs[s], np.diff(np.r_[s, len(cs)]), ny, nx))
    eccodes.codes_set(g, 'missingValue', -9999.0); v = eccodes.codes_get_values(g).astype(np.float32); eccodes.codes_release(g); v[v < -9000] = 0; r = []
    for o, s, u, n, ny, nx in G: w = v[o]; a = np.full(ny * nx, np.nan, np.float32); a[u] = np.maximum.reduceat(w, s); b = np.full(ny * nx, np.nan, np.float32); b[u] = np.add.reduceat(w, s) / n; r.append((a.reshape(ny, nx), b.reshape(ny, nx)))
    return r
D = [dtm.date(2021, 1, 1) + dtm.timedelta(k) for k in range(1826)]; D = D[::-1][K::N]; ex = ThreadPoolExecutor(9); t0 = time.time(); n = 0
for d in D:
    f = f'bg/{d:%Y%m%d}.npz'
    if os.path.exists(f): continue
    idx = dict(ex.map(index, [(d, h) for h in sorted({w[1] for w in W})])); M = list(ex.map(msg, [(d, w, idx) for w in W])); A, B, C = (np.full((len(W), *s), np.nan, np.float32) for s in ((15, 27), (15, 27), (71, 131)))
    for q, m in enumerate(M):
        if m is not None and m[:4] == b'GRIB': r = dec(m); A[q], B[q] = r[0]; C[q] = r[1][0]
    np.savez_compressed(f, mx=A, mean=B, fine=C.astype(np.float16)); n += 1
    if n % 25 == 1: print(d, n, 'of', len(D), round(time.time() - t0), 's', 'missing', [w[0] + str(w[1]) for q, w in enumerate(W) if np.isnan(A[q]).all()], flush=True)
print('done', flush=True)
