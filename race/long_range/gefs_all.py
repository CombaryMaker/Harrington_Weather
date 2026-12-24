# NOAA's ensemble (GEFS mean and spread, 12 UTC run) 10 to 13 days ahead for the afternoon (18-00 UTC) and evening (00-06 UTC) categories, 384 stations, four sizes.
# Usage: python3 gefs_all.py pm|ev K N        pm: May-September. ev: May-September (the cold months are in gefs/).    -> gpm/ or gev/ YYYYMMDD.npy by run date
import sys, os, time, datetime as dtm, numpy as np; KIND, K, N = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); sys.argv = ['x', '0', '1']
import gefs as G, eccodes; from concurrent.futures import ThreadPoolExecutor; from scipy.ndimage import uniform_filter
V = [('APCP', 'surface'), ('TMP', '2 m'), ('RH', '2 m'), ('CAPE', '180-0'), ('PWAT', 'entire'), ('CIN', '180-0'), ('TMP', '850 mb'), ('RH', '700 mb'), ('HGT', '500 mb'), ('TCDC', 'entire'), ('UGRD', '10 m'), ('VGRD', '10 m')]; LEADS = (10, 11, 12, 13); OUT = 'gpm' if KIND == 'pm' else 'gev'
def one(a):
    d, l, w = a; h = (12 if KIND == 'pm' else 18) + 24 * (l - 1); u = f'https://noaa-gefs-pds.s3.amazonaws.com/gefs.{d:%Y%m%d}/12/atmos/pgrb2ap5/{w}.t12z.pgrb2a.0p50.f{h:03d}'; i = G.get(u + '.idx'); out = np.full((len(V), 4, len(G.ST)), np.nan, np.float32)
    if i is None: return out
    L = [x.split(':') for x in i.decode().strip().split('\n')]
    for q, (n, lv) in enumerate(V):
        k = [k for k, x in enumerate(L) if len(x) > 5 and x[3] == n and x[4].startswith(lv)]
        if not k: continue
        m = G.get(u, int(L[k[0]][1]), int(L[k[0] + 1][1]) - 1 if k[0] + 1 < len(L) else ''); g = eccodes.codes_new_from_message(m); eccodes.codes_set(g, 'missingValue', 1e20); v = eccodes.codes_get_values(g).reshape(361, 720).astype(np.float32); eccodes.codes_release(g); v[v > 1e19] = 0
        for z, s in enumerate((1, 3, 5, 9)): out[q, z] = (uniform_filter(v, s, mode=('nearest', 'wrap')) if s > 1 else v)[G.J, G.I]
    return out
os.makedirs(OUT, exist_ok=True); D = [dtm.date(2020, 9, 24) + dtm.timedelta(k) for k in range(1925)]; D = [d for d in D if d <= dtm.date(2025, 12, 31) and (d.month in (5, 6, 7, 8, 9) or (d.month == 4 and d.day > 15))][::-1][K::N]; ex = ThreadPoolExecutor(16); t0 = time.time(); n = 0
for d in D:
    f = f'{OUT}/{d:%Y%m%d}.npy'
    if os.path.exists(f): continue
    X = list(ex.map(one, [(d, l, w) for l in LEADS for w in ('geavg', 'gespr')])); np.save(f, np.stack([np.concatenate([X[2 * k], X[2 * k + 1]]) for k in range(len(LEADS))])); n += 1
    if n % 50 == 1: print(d, n, 'of', len(D), round(time.time() - t0), 's', flush=True)
print('done')
