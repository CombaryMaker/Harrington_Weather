# ECMWF's 50-member ensemble from ECMWF's own open data (CC-BY-4.0), 12 UTC run, same outputs as ens_wb.py, for North America (00-06 UTC) and Europe (18-24 UTC).
# Usage: python3 ens_open.py FIRST LAST [workers] [na|eu]     run dates; writes ens/ and ens_eu/ YYYYMMDD_<lead>.npz by the date D of the evening
import sys, os, json, time, threading, datetime as dtm, numpy as np, requests, eccodes
from concurrent.futures import ThreadPoolExecutor
S = requests.Session(); S.mount('https://', requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=32))
AMT = [0.254, 1.0, 2.54, 5.08, 10.0, 12.7, 20.0, 25.4]; LA = np.arange(90, -90.1, -0.25); LO = np.arange(-180, 180, 0.25)
def sl(a, b, c, d): j = np.nonzero((LA >= a) & (LA <= b))[0]; i = np.nonzero((LO >= c) & (LO <= d))[0]; return slice(j[0], j[-1] + 1), slice(i[0], i[-1] + 1)
BX = {'na': sl(24.0, 50.0, -126.0, -66.0), 'eu': sl(35.0, 71.5, -25.0, 42.0)}
def get(u, a=None, b=None):
    for k in range(6):
        try:
            r = S.get(u, headers={} if a is None else {'Range': f'bytes={a}-{b}'}, timeout=90)
            if r.status_code == 404: return None
            r.raise_for_status(); return r.content
        except Exception: time.sleep(2 * (k + 1))
def base(R): p = '0p4-beta' if R < dtm.date(2024, 2, 29) else 'ifs/0p25'; return f'https://storage.googleapis.com/ecmwf-open-data/{R:%Y%m%d}/12z/{p}/enfo/{R:%Y%m%d}120000-'
def field(R, step, par, pool):
    """50 members on the two boxes; perturbed members only"""
    u = base(R) + f'{step}h-enfo-ef'; t = get(u + '.index')
    if t is None: return None
    L = [json.loads(x) for x in t.decode().strip().split('\n')]; L = sorted([x for x in L if x['param'] == par and x.get('type') == 'pf'], key=lambda x: int(x['number']))
    if len(L) < 40: return None
    def one(x):
        g = eccodes.codes_new_from_message(get(u + '.grib2', x['_offset'], x['_offset'] + x['_length'] - 1)); nj, ni, lo0 = (eccodes.codes_get(g, k) for k in ('Nj', 'Ni', 'longitudeOfFirstGridPointInDegrees'))
        v = eccodes.codes_get_values(g).reshape(nj, ni).astype(np.float32); eccodes.codes_release(g)
        if ni == 900: lo = (lo0 + np.arange(900) * 0.4 + 180) % 360 - 180; o = np.argsort(lo); v = v[:, o]; lo = lo[o]; jj = np.round((90 - LA) / 0.4).astype(int); ii = np.round((LO - lo[0]) / 0.4).astype(int) % 900; v = v[jj][:, ii]   # 0.4-degree files (before 29 Feb 2024): nearest point
        elif abs(((lo0 + 180) % 360) - 0) > 0.01: v = np.roll(v, 720, 1)
        return {b: v[c] for b, c in BX.items()}
    X = list(pool.map(one, L)); return {b: np.stack([x[b] for x in X]) for b in BX}
def save(f, v, T):
    v = np.maximum(v * 1000.0, 0)[:, ::-1]; w = np.sort(v, 0); n = len(v); o = {'na_n': np.stack([(v >= q).sum(0) for q in AMT]).astype(np.uint8), 'na_m': np.stack([np.minimum(z * 100, 65000) for z in (w.mean(0), w[int(n * .9) - 1 if n < 50 else 44], w[-1])]).astype(np.uint16), 'members': np.uint8(n)}
    if T is not None: T = T[:, ::-1]; o['na_s'] = ((v >= 2.54) & (T <= 274.15)).sum(0).astype(np.uint8); o['na_t'] = (T.mean(0) * 100).astype(np.uint16)
    np.savez_compressed(f, **o)
if __name__ == '__main__':
    a, b = (dtm.date.fromisoformat(x) for x in sys.argv[1:3]); WH = sys.argv[4] if len(sys.argv) > 4 else 'na'; pool = ThreadPoolExecutor(int(sys.argv[3]) if len(sys.argv) > 3 else 16); os.makedirs('ens', exist_ok=True); os.makedirs('ens_eu', exist_ok=True); t0 = time.time(); n = 0
    for q in range((b - a).days + 1):
        R = b - dtm.timedelta(q)
        for l in (5, 4, 3, 2, 1):
            D = R + dtm.timedelta(l - 1); f = f'ens/{D:%Y%m%d}_{l}.npz'; fe = f'ens_eu/{D:%Y%m%d}_{l}.npz'; h = 24 * (l - 1)
            g, s0, s1, bx = (f, 12, 18, 'na') if WH == 'na' else (fe, 6, 12, 'eu')
            if os.path.exists(g): continue
            cold = D.month in (10, 11, 12, 1, 2, 3, 4); x0, x1 = field(R, h + s0, 'tp', pool), field(R, h + s1, 'tp', pool); T = field(R, h + s1, '2t', pool) if cold else None
            if x0 is None or x1 is None or (cold and T is None): print('missing', R, l, flush=True); continue
            save(g, x1[bx] - x0[bx], T[bx] if cold else None)
        n += 1
        if n % 5 == 0: print(R, n, 'runs', round(time.time() - t0), 's', flush=True)
    print('done', a, b, flush=True)
