# NOAA GEFS mean and spread, afternoon 18-00 UTC, leads 14, 15, 16: only the fields long_cat.py uses, in the layout of gefs_all.py. Usage: python3 gefs_far.py K N   Michael Hugh Harrington
import sys, os, time, datetime as dtm, numpy as np; KK, N = int(sys.argv[1]), int(sys.argv[2]); sys.argv = ['x', '0', '1']
import gefs as G, eccodes; from concurrent.futures import ThreadPoolExecutor; from scipy.ndimage import uniform_filter
V = {0: ('APCP', 'surface'), 1: ('TMP', '2 m'), 2: ('RH', '2 m'), 3: ('CAPE', '180-0'), 4: ('PWAT', 'entire'), 5: ('CIN', '180-0')}; USE = {'geavg': (0, 1, 2, 3, 4, 5), 'gespr': (0, 1, 3, 4)}; LEADS = (14, 15, 16); OUT = 'gpmf'
def one(a):
    d, l, w = a; h = 12 + 24 * (l - 1); u = f'https://noaa-gefs-pds.s3.amazonaws.com/gefs.{d:%Y%m%d}/12/atmos/pgrb2ap5/{w}.t12z.pgrb2a.0p50.f{h:03d}'; i = G.get(u + '.idx'); out = np.full((12, 4, len(G.ST)), np.nan, np.float32)
    if i is None: return out
    L = [x.split(':') for x in i.decode().strip().split('\n')]
    for q in USE[w]:
        n, lv = V[q]; k = [k for k, x in enumerate(L) if len(x) > 5 and x[3] == n and x[4].startswith(lv)]
        if not k: continue
        m = G.get(u, int(L[k[0]][1]), int(L[k[0] + 1][1]) - 1 if k[0] + 1 < len(L) else ''); g = eccodes.codes_new_from_message(m); eccodes.codes_set(g, 'missingValue', 1e20); v = eccodes.codes_get_values(g).reshape(361, 720).astype(np.float32); eccodes.codes_release(g); v[v > 1e19] = 0
        for z, s in enumerate((1, 3, 5, 9)): out[q, z] = (uniform_filter(v, s, mode=('nearest', 'wrap')) if s > 1 else v)[G.J, G.I]
    return out
os.makedirs(OUT, exist_ok=True); D = sorted({dtm.date(y, 5, 1) + dtm.timedelta(k - l + 1) for y in range(2021, 2026) for k in range(153) for l in LEADS})[::-1][KK::N]; ex = ThreadPoolExecutor(24); t0 = time.time(); n = 0
def day(d):
    f = f'{OUT}/{d:%Y%m%d}.npy'
    if os.path.exists(f): return
    X = [one((d, l, w)) for l in LEADS for w in ('geavg', 'gespr')]; np.save(f, np.stack([np.concatenate([X[2 * k], X[2 * k + 1]]) for k in range(3)]))
for _ in ex.map(day, D):
    n += 1
    if n % 50 == 1: print(n, 'of', len(D), round(time.time() - t0), 's', flush=True)
print('done')
