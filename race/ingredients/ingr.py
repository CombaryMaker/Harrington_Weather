# INGREDIENTS a forecaster looks at and our forecasts did not have, from the same HRRR 18 UTC run (hours 8 and 11, inside the evening 00-06 UTC). As issued.
# Groups: lift (rising air, sharpening of fronts), supply (moisture carried by the low-level wind and where it piles up), terrain (wind blowing uphill), melting
# (wet-bulb temperatures by height, depth of the warm and cold layers), growth (the snow-growth zone, 10 F to 0 F or -12 to -18 C), steering (500-mb flow).
# Harrington Weather, Michael Hugh Harrington. Patent Pending. Usage: python3 ingr.py K N         writes in/YYYYMMDD.npy; python3 ingr.py names
import sys, os, time, datetime as dtm, numpy as np
sys.path.insert(0, '/home/claude/front'); a_ = sys.argv[1:]; 
from concurrent.futures import ThreadPoolExecutor
from scipy.ndimage import gaussian_filter, uniform_filter, map_coordinates
import requests, eccodes
S = requests.Session(); S.mount('https://', requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=32)); B = 'https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{:%Y%m%d}/conus/hrrr.t18z.wrfsfcf{:02d}.grib2'
P = np.load('points.npz'); C = 5; CJ, CI = (P['j'] - 2) / C, (P['i'] - 2) / C; DX = 15e3
F = {**{f'T{p}': ('TMP', f'{p} mb') for p in (925, 850, 700, 500)}, **{f'D{p}': ('DPT', f'{p} mb') for p in (925, 850, 700)}, **{f'{c}{p}': (n, f'{p} mb') for p in (925, 850, 700, 500) for c, n in (('U', 'UGRD'), ('V', 'VGRD'))}, 'U10': ('UGRD', '10 m above'), 'V10': ('VGRD', '10 m above'), 'T2': ('TMP', '2 m above'), 'D2': ('DPT', '2 m above'),
     'W': ('DZDT', '0.5-0.8'), 'Z500': ('HGT', '500 mb'), 'H0': ('HGT', '0C isotherm'), 'H10': ('HGT', '263 K'), 'H20': ('HGT', '253 K'), 'SRH': ('HLCY', '3000-0'), 'ZS': ('HGT', 'surface')}
def get(u, a=None, b=''):
    for k in range(5):
        try:
            r = S.get(u, headers={} if a is None else {'Range': f'bytes={a}-{b}'}, timeout=60)
            if r.status_code == 404: return None
            r.raise_for_status(); return r.content
        except Exception: time.sleep(2 * (k + 1))
def field(u, r):
    m = get(u, *r)
    if m is None or m[:4] != b'GRIB': return None
    g = eccodes.codes_new_from_message(m); eccodes.codes_set(g, 'missingValue', 1e20); v = eccodes.codes_get_values(g).reshape(1059, 1799).astype(np.float32); eccodes.codes_release(g); v[v > 1e19] = 0.0
    return v[:1055, :1795].reshape(211, C, 359, C).mean((1, 3))
def hour(d, h, ex):
    u = B.format(d, h); i = get(u + '.idx')
    if i is None: return None
    L = [x.split(':') for x in i.decode().strip().split('\n')]; J = {}
    for n, (nm, lv) in F.items():
        q = [k for k, x in enumerate(L) if len(x) > 5 and x[3] == nm and x[4].startswith(lv) and 'max' not in x[5]]
        if q: J[n] = (int(L[q[0]][1]), int(L[q[0] + 1][1]) - 1 if q[0] + 1 < len(L) else '')
    X = dict(zip(J, ex.map(lambda r: field(u, r), J.values()))); return {n: X.get(n) if X.get(n) is not None else np.full((211, 359), np.nan, np.float32) for n in F}
def es(t): return 6.112 * np.exp(17.67 * t / (t + 243.5))
def wetbulb(t, td, p):
    """by halving, degrees C, pressure in mb"""
    e = es(td); lo, hi = np.minimum(td, t), t.copy()
    for _ in range(12): m = (lo + hi) / 2; big = es(m) - p * 0.000665 * (t - m) > e; hi = np.where(big, m, hi); lo = np.where(big, lo, m)
    return (lo + hi) / 2
def grad(f): return np.gradient(f, DX)                                                         # (north, east)
def feats(X):
    sm = lambda f: gaussian_filter(f, 1.5); T = {p: X[f'T{p}'] - 273.15 for p in (925, 850, 700, 500)}; D = {p: np.minimum(X[f'D{p}'] - 273.15, T[p]) for p in (925, 850, 700)}; t2 = X['T2'] - 273.15; d2 = np.minimum(X['D2'] - 273.15, t2); ps = 1013.25 * (1 - 2.2558e-5 * X['ZS']) ** 5.2559
    q = {p: 622 * es(D[p]) / (p - 0.378 * es(D[p])) for p in D}; O = {}                         # grams per kg
    O['lift'] = {'rising air': X['W'] * 100}
    for p in (925, 850, 700):
        th = sm((T[p] + 273.15) * (1000 / p) ** 0.286); ty, tx = grad(th); uy, ux = grad(sm(X[f'U{p}'])); vy, vx = grad(sm(X[f'V{p}'])); m = np.hypot(tx, ty) + 1e-9
        O['lift'][f'front sharpening {p}'] = -(tx * tx * ux + tx * ty * (vx + uy) + ty * ty * vy) / m * 1e5 * 10800
    O['supply'] = {}
    for p in (925, 850): qu, qv = q[p] * X[f'U{p}'], q[p] * X[f'V{p}']; O['supply'].update({f'moisture carried {p}': np.hypot(qu, qv), f'carried north {p}': qv, f'moisture piling up {p}': -(grad(sm(qu))[1] + grad(sm(qv))[0]) * 1e4, f'low-level wind {p}': np.hypot(X[f'U{p}'], X[f'V{p}'])})
    O['supply'].update({'humidity 850': 100 * es(D[850]) / es(T[850]), 'humidity 700': 100 * es(D[700]) / es(T[700])})
    zy, zx = grad(X['ZS']); O['terrain'] = {f'uphill wind {p}': (X[f'U{p}'] * zx + X[f'V{p}'] * zy) * 100 for p in (10, 925, 850)}; O['terrain']['moist uphill 925'] = O['terrain']['uphill wind 925'] * q[925]; O['terrain']['ruggedness'] = np.hypot(zx, zy) * 1000
    w = {p: wetbulb(T[p], D[p], float(p)) for p in D}; w2 = wetbulb(t2, d2, ps); mx = np.maximum(np.maximum(w[925], w[850]), w[700])
    O['melting'] = {'wet bulb ground': w2, **{f'wet bulb {p}': w[p] for p in w}, 'warmest wet bulb aloft': mx, 'warm layer strength': sum(np.maximum(w[p], 0) for p in w), 'cold layer strength': np.minimum(w2, 0) + np.minimum(w[925], 0) * (ps > 930), 'warm over cold': mx - w2, 'freezing level above ground': X['H0'] - X['ZS'], 'dry air to cool': t2 - w2}
    O['growth'] = {'zone height': (X['H10'] + X['H20']) / 2 - X['ZS'], 'zone depth': X['H20'] - X['H10'], 'zone humidity and lift': X['W'] * 100 * es(D[700]) / es(T[700]) * np.exp(-((T[700] + 15) / 6) ** 2), 'temperature 700': T[700], 'temperature 500': T[500]}
    z = gaussian_filter(X['Z500'], 6); vy = grad(gaussian_filter(X['V500'], 5))[1] - grad(gaussian_filter(X['U500'], 5))[0]; g = grad(vy)
    O['steering'] = {'500 height': z, 'spin 500': vy * 1e5, 'spin arriving 500': -(X['U500'] * g[1] + X['V500'] * g[0]) * 1e9, '500 wind': np.hypot(X['U500'], X['V500']), 'west wind 500': X['U500'], 'south wind 500': X['V500'], 'cooling with height': T[850] - T[500], 'low-level turning': X['SRH']}
    return O
def names(): return [(g, n, s) for g, n in NM for s in ('point', 'near', 'wide')]
NM = None
def table(X):
    global NM
    O = feats(X); NM = [(g, n) for g in O for n in O[g]]; A = [np.nan_to_num(O[g][n]) for g, n in NM]; return np.stack([map_coordinates(b, [CJ, CI], order=1, mode='nearest') for a in A for b in (a, uniform_filter(a, 5), uniform_filter(a, 15))], 1).astype(np.float32)
if __name__ == '__main__':
    K, N = int(a_[0]), int(a_[1]); os.makedirs('in', exist_ok=True); D = [dtm.date(2020, 1, 1) + dtm.timedelta(k) for k in range(2192)]; D = [d for d in D][::-1][K::N]; D.sort(key=lambda d: 4 < d.month < 10)
    if os.environ.get('DAYS'): D = [dtm.date.fromisoformat(x) for x in os.environ['DAYS'].split(',')]
    ex = ThreadPoolExecutor(14); t0 = time.time(); n = 0
    for d in D:
        f = f'in/{d:%Y%m%d}.npy'
        if os.path.exists(f): continue
        A = [hour(d, h, ex) for h in (8, 11)]
        if any(x is None for x in A): print(d, 'missing', flush=True); continue
        np.save(f, np.concatenate([table(x) for x in A], 1)); n += 1
        if not os.path.exists('names.json'): import json; json.dump(names(), open('names.json', 'w'))
        if n % 50 == 1: print(d, n, 'of', len(D), round(time.time() - t0), 's', flush=True)
    print('done', flush=True)
