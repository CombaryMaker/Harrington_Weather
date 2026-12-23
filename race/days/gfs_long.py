# FOUR AND FIVE DAYS AHEAD: NOAA GFS 0.25-degree forecasts at the stations. Michael Hugh Harrington. Patent Pending. Measured values only.
# One GFS 18 UTC run (date R) serves the evening of R+3 (day 4, hours 75-84, amounts from hour 72) and of R+4 (day 5, hours 99-108, from 96),
# and, with LEADS=6, of R+5 (day 6, hours 123-132, from 120; it only feeds day 5),
# plus the afternoon before it (18-24 UTC) in May to September and the night after it (06-12 UTC) in October to April. Files are named by R.
# rain/ 7 fields x 4 hours x 4 sizes; snow/ 12 fields (Oct-Apr); temp/ T2, dew point, U, V x 3 hours x 4 sizes. Method as in gfs_day3.py.
# Usage: python3 gfs_long.py K N [YYYY-MM-DD ...]
import sys, os, datetime as dtm, numpy as np, requests, eccodes, time, pandas as pd
from concurrent.futures import ThreadPoolExecutor
K, N = int(sys.argv[1]), int(sys.argv[2])
RAIN = ['APCP', 'PWAT', 'CAPE', 'CONV', 'DPT', 'U', 'V']; SNOW = ['APCP', 'SNOWW', 'CSNOW', 'CFRZR', 'CPOFP', 'T2', 'T925', 'T850', 'T700', 'DPT', 'CONV', 'SNOD']; TEMP = ['T2', 'DPT', 'U', 'V']
MAXT = {'APCP', 'SNOWW', 'CONV', 'CSNOW', 'CFRZR', 'CPOFP', 'CAPE'}
SURF = ['2t', '2d', '10u', '10v']; WARM = ['tp', 'acpcp', 'pwat', 'cape'] + SURF; COLD = WARM + ['t925', 't850', 't700', 'csnow', 'cfrzr', 'cpofp', 'sde']
IDX = {'tp': ('APCP', 'surface'), 'acpcp': ('ACPCP', 'surface'), 'pwat': ('PWAT', 'entire'), 'cape': ('CAPE', 'surface'), '2t': ('TMP', '2 m above'), '2d': ('DPT', '2 m above'),
       '10u': ('UGRD', '10 m above'), '10v': ('VGRD', '10 m above'), 't925': ('TMP', '925 mb'), 't850': ('TMP', '850 mb'), 't700': ('TMP', '700 mb'),
       'csnow': ('CSNOW', 'surface'), 'cfrzr': ('CFRZR', 'surface'), 'cpofp': ('CPOFP', 'surface'), 'sde': ('SNOD', 'surface')}
S = requests.Session(); S.mount('https://', requests.adapters.HTTPAdapter(pool_connections=64, pool_maxsize=64))
def get(url, a=None, b=None):
    for k in range(5):
        try:
            r = S.get(url, headers={} if a is None else {'Range': f'bytes={a}-{b}'}, timeout=120)
            if r.status_code == 404: return None
            r.raise_for_status(); return r.content
        except Exception: time.sleep(3 * (k + 1))
    return None
def size(url):
    for k in range(5):
        try:
            r = S.head(url, timeout=60)
            if r.status_code == 404: return 0
            r.raise_for_status(); return int(r.headers['Content-Length'])
        except Exception: time.sleep(3 * (k + 1))
    return 0
def b0(h): return (h - 1) // 6 * 6                                      # GFS amounts restart every 6 hours
def name(g, h):
    G = lambda x: eccodes.codes_get(g, x); n, tl, lv, st = G('shortName'), G('typeOfLevel'), G('level'), G('stepType'); bk = f'{b0(h)}-{h}'
    if n in ('tp', 'acpcp'): return n if (tl == 'surface' and G('stepRange') == bk) else None
    if n in ('csnow', 'cfrzr'): return n if (st == 'avg' and G('stepRange') == bk) else None
    if n == 't' and tl == 'isobaricInhPa' and lv in (925, 850, 700): return f't{lv}'
    if n in ('cape', 'cpofp', 'sde') and tl == 'surface' and st == 'instant': return n
    return n if n in ('pwat', '2t', '2d', '10u', '10v') else None
def values(g):
    assert (eccodes.codes_get(g, 'Nj'), eccodes.codes_get(g, 'Ni')) == (721, 1440); return eccodes.codes_get_values(g).reshape(721, 1440).astype(np.float32)
def scan(b, off, h, need, out, pos):
    p = b.find(b'GRIB')
    while p >= 0 and p + 16 <= len(b):
        l = int.from_bytes(b[p + 8:p + 16], 'big')
        if b[p + 7] != 2 or l < 100 or l > 5_000_000: p = b.find(b'GRIB', p + 4); continue
        if p + l > len(b): break
        if b[p + l - 4:p + l] != b'7777': p = b.find(b'GRIB', p + 4); continue
        g = eccodes.codes_new_from_message(b[p:p + l]); n = name(g, h)
        if n in need and n not in out: out[n] = values(g); pos[n] = (off + p, off + p + l)
        eccodes.codes_release(g); p = b.find(b'GRIB', p + l)
import threading
ONE = threading.Lock(); FRAC = {}; WHOLE = [0]
GR = [('t700',), ('t850',), ('t925',), ('sde', '2t', '2d', '10u', '10v', 'cpofp', 'tp', 'acpcp', 'csnow', 'cfrzr'), ('cape', 'pwat')]
def ncar(d, h, need):
    """no index files before 2021: each group of fields is looked for where it was in the last file read, then in a wider piece, then in the whole file"""
    u = f'https://data.gdex.ucar.edu/d084001/{d[:4]}/{d}/gfs.0p25.{d}18.f{h:03d}.grib2'; out, pos = {}, {}; n = size(u)
    if not n: return None
    old = FRAC.get(h)
    if old:
        for m in (2_200_000, 9_000_000):
            for g in GR:
                w = [k for k in g if k in need]; miss = [k for k in w if k not in out]
                if not miss or any(k not in old for k in miss): continue
                r = n / old['n']; a = max(int(min(old[k][0] for k in miss) * r) - m, 0); z = min(int(max(old[k][1] for k in miss) * r) + m, n - 1)
                b = get(u, a, z)
                if b: scan(b, a, h, need, out, pos)
    if any(k not in out for k in need):
        with ONE:
            b = get(u); WHOLE[0] += 1; out, pos = {}, {}
            if b: scan(b, 0, h, need if old else COLD, out, pos)
            b = None
    if pos: FRAC[h] = {**(old or {}), **pos, 'n': n} if not old else {**{k: (int(v[0] * n / old['n']), int(v[1] * n / old['n'])) for k, v in old.items() if k != 'n'}, **pos, 'n': n}
    return out
def aws(d, h, need):
    p = 'atmos/' if d >= '20210322' else ''; u = f'https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{d}/18/{p}gfs.t18z.pgrb2.0p25.f{h:03d}'; idx = get(u + '.idx')
    if idx is None: return ncar(d, h, need)
    rows = [l.split(':') for l in idx.decode().strip().split('\n')]; want = {}
    for k in need:
        nm, lv = IDX[k]
        for i, r in enumerate(rows):
            if len(r) < 6 or r[3] != nm or not r[4].startswith(lv): continue
            if k in ('tp', 'acpcp', 'csnow', 'cfrzr') and not r[5].startswith(f'{b0(h)}-{h} hour ' + ('acc' if k in ('tp', 'acpcp') else 'ave')): continue
            want[k] = (int(r[1]), int(rows[i + 1][1]) - 1); break
    out = {}
    for k, b in zip(want, SUB.map(lambda ab: get(u, *ab), want.values())):
        if not b: continue
        if b[:4] != b'GRIB' or b[-4:] != b'7777' or int.from_bytes(b[8:16], 'big') != len(b): return ncar(d, h, need)
        g = eccodes.codes_new_from_message(b); same = name(g, h) == k
        if same: out[k] = values(g)
        eccodes.codes_release(g)
        if not same: return ncar(d, h, need)
    return out
SUB = ThreadPoolExecutor(24)
ST = pd.read_csv('stations.csv'); NS = len(ST); PJ = np.rint((90 - ST.lat.values) * 4).astype(int); PI = np.rint((ST.lon.values % 360) * 4).astype(int)
OFF = {r: np.array([(a, b) for a in range(-r, r + 1) for b in range(-r, r + 1)]) for r in (1, 2, 4)}
def stats(f, mx):
    out = [f[PJ, PI]]
    for r in (1, 2, 4):
        w = f[PJ[:, None] + OFF[r][:, 0], PI[:, None] + OFF[r][:, 1]]; out.append(w.max(1) if (mx and r < 4) else w.mean(1))
    return out
DIR = ('atmos',)
def one(day, lead):
    """R = day; lead 4, 5 or 6"""
    B = 24 * (lead - 1); D = day + dtm.timedelta(days=lead - 1); cold = D.month >= 10 or D.month <= 4; warm = 5 <= D.month <= 9; run = f'{day:%Y%m%d}'
    H4 = [B + 3, B + 6, B + 9, B + 12]; TH = [B, B + 3, B + 6] if warm else [B + 12, B + 15, B + 18]; TH = TH if lead < 6 else []; allh = sorted(set(H4 + TH)); src = aws if run >= '20210101' else ncar
    res = dict(zip(allh, POOL.map(lambda h: src(run, h, (COLD if cold else WARM) if h in H4 else SURF) or {}, allh))); A = {h: {} for h in allh}; mid = B + 6
    for h in allh:
        r, o = res[h], A[h]
        for k, v in (('pwat', 'PWAT'), ('cape', 'CAPE'), ('2t', 'T2'), ('2d', 'DPT'), ('10u', 'U'), ('10v', 'V'), ('t925', 'T925'), ('t850', 'T850'), ('t700', 'T700'), ('cpofp', 'CPOFP'), ('sde', 'SNOD')):
            if k in r: o[v] = r[k]
        if h not in H4: continue
        p = None if h in (B + 3, B + 9) else h - 3; late = h > mid; m_ = A[mid] if late else {}
        if 'tp' in r and (not late or 'APCP' in m_): o['APCP'] = r['tp'] + (m_['APCP'] if late else 0)
        if 'acpcp' in r and (p is None or 'acpcp' in res[p]): o['CONV'] = np.maximum(r['acpcp'] - (res[p]['acpcp'] if p else 0), 0)
        for k, v in (('csnow', 'CSNOW'), ('cfrzr', 'CFRZR')):
            if k in r and (p is None or k in res[p]): o[v] = np.clip(2 * r[k] - res[p][k], 0, 1) if p else np.clip(r[k], 0, 1)
        if 'tp' in r and 'csnow' in r and (not late or 'SNOWW' in m_): o['SNOWW'] = r['tp'] * np.clip(r['csnow'], 0, 1) + (m_['SNOWW'] if late else 0)
    ok = 0; cache = {}; out_ = []
    for kind, L, HH, do in (('rain', RAIN, H4, True), ('snow', SNOW, H4, cold), ('temp', TEMP, TH, bool(TH))):
        if not do: continue
        M = np.full((NS, len(L) * len(HH) * 4), np.nan, np.float32)
        for hi, h in enumerate(HH):
            for fi, f in enumerate(L):
                if f in A[h]:
                    if (h, f) not in cache: cache[h, f] = stats(A[h][f], f in MAXT); ok += 1
                    for q in range(4): M[:, (hi * len(L) + fi) * 4 + q] = cache[h, f][q]
        out_.append((f'd{lead}/{kind}/{run}.npy', M))
    for fn, M in out_[::-1]: np.save(fn + f'.{K}.npy', M); os.replace(fn + f'.{K}.npy', fn)
    return ok
if __name__ == '__main__':
    LEADS = [int(x) for x in os.environ.get('LEADS', '4,5').split(',')]
    for l in LEADS:
        for k in ('rain', 'snow', 'temp'): os.makedirs(f'd{l}/{k}', exist_ok=True)
    days = []; d = dtm.date(2015, 1, 15)
    while d <= dtm.date(2025, 12, 28): days.append(d); d += dtm.timedelta(days=1)
    # learn years: two run days on, two off (neighbouring days say nearly the same; pairs keep 'yesterday's forecast'). From 2021: every day.
    days = [x for x in days if x.year >= 2021 or (x - dtm.date(2015, 1, 15)).days % 4 < 2]
    n0 = len(days); a = n0 * K // N; b = n0 * (K + 1) // N; days = days[a:b]
    if len(sys.argv) > 3: days = [dtm.date.fromisoformat(x) for x in sys.argv[3:]]
    POOL = ThreadPoolExecutor(7); t0 = time.time(); made = 0
    for day in days:
        todo = [l for l in LEADS if not os.path.exists(f'd{l}/{"temp" if l < 6 else "rain"}/{day:%Y%m%d}.npy')]
        if not todo: continue
        ok = [one(day, l) for l in todo]; made += 1
        if made % 20 == 1: print(day, 'fields', ok, '| days', made, 'of', len(days), '| whole files', WHOLE[0], round(time.time() - t0), 's', flush=True)
    print('done', K, N, round(time.time() - t0), 's', flush=True)
