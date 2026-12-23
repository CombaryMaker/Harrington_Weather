# THREE DAYS AHEAD: NOAA GFS 0.25-degree forecasts at the stations.
# Michael Hugh Harrington (Sets, Cascades, Multi-Line, multi-size Complexity). Patent Pending. Measured values only.
# License: LICENSE.txt (free for weather-related use). The tutorial with every step in words: https://michaelharrington.com/climate.html
# For the evening 00-06 UTC that follows date D: GFS 18 UTC run of date D-2, hours 51, 54, 57, 60; amounts counted from hour 48.
# Runs before 2021: NSF NCAR archive d084001 (no index files: a slice around the expected place is read and searched, and the whole
# file is read if a field is not in it). From 2021: NOAA's AWS archive, by index. Files are named by date D, day3/gfs_rain and day3/gfs_snow.
# CONV = convective rain of the last 3 hours, CSNOW / CFRZR = share of the last 3 hours with snow / freezing rain, SNOWW = snow water.
# Sizes: the nearest grid point, then 3x3, 5x5 and 9x9 points around it (0.25 degree apart).
# Usage: python3 gfs_day3.py K N         (worker K of N takes one run of days; finished days are skipped)
import sys, os, datetime as dtm, numpy as np, requests, eccodes, time, pandas as pd
from concurrent.futures import ThreadPoolExecutor
K, N = int(sys.argv[1]), int(sys.argv[2]); HOURS = [51, 54, 57, 60]
RAIN = ['APCP', 'PWAT', 'CAPE', 'CONV', 'DPT', 'U', 'V']
SNOW = ['APCP', 'SNOWW', 'CSNOW', 'CFRZR', 'CPOFP', 'T2', 'T925', 'T850', 'T700', 'DPT', 'CONV', 'SNOD']
MAXT = {'APCP', 'SNOWW', 'CONV', 'CSNOW', 'CFRZR', 'CPOFP', 'CAPE'}
NEED = ['tp', 'acpcp', 'pwat', 'cape', '2t', '2d', '10u', '10v', 't925', 't850', 't700', 'csnow', 'cfrzr', 'cpofp', 'sde']
IDX = {'tp': ('APCP', 'surface'), 'acpcp': ('ACPCP', 'surface'), 'pwat': ('PWAT', 'entire'), 'cape': ('CAPE', 'surface'), '2t': ('TMP', '2 m above'), '2d': ('DPT', '2 m above'),
       '10u': ('UGRD', '10 m above'), '10v': ('VGRD', '10 m above'), 't925': ('TMP', '925 mb'), 't850': ('TMP', '850 mb'), 't700': ('TMP', '700 mb'),
       'csnow': ('CSNOW', 'surface'), 'cfrzr': ('CFRZR', 'surface'), 'cpofp': ('CPOFP', 'surface'), 'sde': ('SNOD', 'surface')}
S = requests.Session(); S.mount('https://', requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=32))
def get(url, a=None, b=None):
    for k in range(5):
        try:
            r = S.get(url, headers={} if a is None else {'Range': f'bytes={a}-{b}'}, timeout=120)
            if r.status_code == 404: return None, 0
            r.raise_for_status(); return r.content, 0
        except Exception: time.sleep(3 * (k + 1))
    return None, 0
def size(url):
    for k in range(5):
        try:
            r = S.head(url, timeout=60)
            if r.status_code == 404: return 0
            r.raise_for_status(); return int(r.headers['Content-Length'])
        except Exception: time.sleep(3 * (k + 1))
    return 0
def bucket(h): return f'{48 if h <= 54 else 54}-{h}'
def name(g, h):
    G = lambda x: eccodes.codes_get(g, x); n, tl, lv, st = G('shortName'), G('typeOfLevel'), G('level'), G('stepType')
    if n in ('tp', 'acpcp'): return n if (tl == 'surface' and G('stepRange') == bucket(h)) else None
    if n in ('csnow', 'cfrzr'): return n if (st == 'avg' and G('stepRange') == bucket(h)) else None
    if n == 't' and tl == 'isobaricInhPa' and lv in (925, 850, 700): return f't{lv}'
    if n in ('cape', 'cpofp', 'sde') and tl == 'surface' and st == 'instant': return n
    return n if n in ('pwat', '2t', '2d', '10u', '10v') else None
def values(g):
    assert (eccodes.codes_get(g, 'Nj'), eccodes.codes_get(g, 'Ni')) == (721, 1440); return eccodes.codes_get_values(g).reshape(721, 1440).astype(np.float32)
def scan(b, off, h, out, pos):
    """every complete GRIB2 message in the slice b (which starts at file offset off)"""
    p = b.find(b'GRIB')
    while p >= 0 and p + 16 <= len(b):
        l = int.from_bytes(b[p + 8:p + 16], 'big')
        if b[p + 7] != 2 or l < 100 or l > 5_000_000: p = b.find(b'GRIB', p + 4); continue
        if p + l > len(b): break
        if b[p + l - 4:p + l] != b'7777': p = b.find(b'GRIB', p + 4); continue
        g = eccodes.codes_new_from_message(b[p:p + l]); n = name(g, h)
        if n in NEED and n not in out: out[n] = values(g); pos[n] = (off + p, off + p + l)
        eccodes.codes_release(g); p = b.find(b'GRIB', p + l)
FRAC = {}; WHOLE = [0]
def ncar(d, h):
    u = f'https://data.gdex.ucar.edu/d084001/{d[:4]}/{d}/gfs.0p25.{d}18.f{h:03d}.grib2'; out, pos = {}, {}
    n = size(u)
    if not n: return None
    if h in FRAC:
        for a, b_, m in FRAC[h]:
            a_, z_ = int(a * n) - m, int(b_ * n) + m; b, _ = get(u, max(a_, 0), min(z_, n - 1))
            if b: scan(b, max(a_, 0), h, out, pos)
    if any(k not in out for k in NEED):
        b, _ = get(u); WHOLE[0] += 1; out, pos = {}, {}
        if b: scan(b, 0, h, out, pos)
    if all(k in out for k in NEED):
        sf = [pos[k] for k in NEED if k not in ('t925', 't850', 't700')]
        FRAC[h] = [(pos[t][0] / n, pos[t][1] / n, 3_500_000) for t in ('t700', 't850', 't925')] + [(min(x[0] for x in sf) / n, max(x[1] for x in sf) / n, 4_500_000)]
    return out
def aws(d, h):
    p = 'atmos/' if d >= '20210322' else ''; u = f'https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{d}/18/{p}gfs.t18z.pgrb2.0p25.f{h:03d}'
    idx, _ = get(u + '.idx')
    if idx is None: return None
    rows = [l.split(':') for l in idx.decode().strip().split('\n')]; out = {}
    for k in NEED:
        nm, lv = IDX[k]
        for i, r in enumerate(rows):
            if len(r) < 6 or r[3] != nm or not r[4].startswith(lv): continue
            if k in ('tp', 'acpcp', 'csnow', 'cfrzr') and not r[5].startswith(bucket(h) + ' hour ' + ('acc' if k in ('tp', 'acpcp') else 'ave')): continue
            b, _ = get(u, int(r[1]), int(rows[i + 1][1]) - 1)
            if not b: break
            if b[:4] != b'GRIB' or b[-4:] != b'7777' or int.from_bytes(b[8:16], 'big') != len(b): return ncar(d, h)      # NOAA's index does not fit its file (e.g. 29 Nov 2022)
            g = eccodes.codes_new_from_message(b); same = name(g, h) == k
            if same: out[k] = values(g)
            eccodes.codes_release(g)
            if not same: return ncar(d, h)
            break
    return out
ST = pd.read_csv('stations.csv'); NS = len(ST); PJ = np.rint((90 - ST.lat.values) * 4).astype(int); PI = np.rint((ST.lon.values % 360) * 4).astype(int)
WIN = {r: [(slice(j - r, j + r + 1), slice(i - r, i + r + 1)) for j, i in zip(PJ, PI)] for r in (1, 2, 4)}
def stats(f, mx): return [f[PJ, PI]] + [np.array([(f[w].max() if (mx and r < 4) else f[w].mean()) for w in WIN[r]], np.float32) for r in (1, 2, 4)]
if __name__ == '__main__':
    os.makedirs('day3/gfs_rain', exist_ok=True); os.makedirs('day3/gfs_snow', exist_ok=True)
    days = []; d = dtm.date(2015, 1, 17)
    while d <= dtm.date(2025, 12, 31): days.append(d); d += dtm.timedelta(days=1)
    n0 = len(days); a = n0 * K // N; b = n0 * (K + 1) // N; days = days[a:b]             # a run of days each: the file layout changes slowly
    if len(sys.argv) > 3: days = [dtm.date.fromisoformat(x) for x in sys.argv[3:]]
    pool = ThreadPoolExecutor(4); t0 = time.time(); made = 0
    for day in days:
        fr = f'day3/gfs_rain/{day:%Y%m%d}.npy'; fs = f'day3/gfs_snow/{day:%Y%m%d}.npy'; cold = day.month >= 10 or day.month <= 4
        if os.path.exists(fr) and (not cold or os.path.exists(fs)): continue
        run = f'{day - dtm.timedelta(days=2):%Y%m%d}'; res = dict(zip(HOURS, pool.map(lambda h: (aws if run >= '20210101' else ncar)(run, h) or {}, HOURS)))
        A = {h: {} for h in HOURS}                                     # the named fields per hour, amounts since hour 48
        for h in HOURS:
            r, o = res[h], A[h]; p = {51: None, 54: 51, 57: None, 60: 57}[h]; b54 = A[54] if h > 54 else {}
            for k, v in (('pwat', 'PWAT'), ('cape', 'CAPE'), ('2t', 'T2'), ('2d', 'DPT'), ('10u', 'U'), ('10v', 'V'), ('t925', 'T925'), ('t850', 'T850'), ('t700', 'T700'), ('cpofp', 'CPOFP'), ('sde', 'SNOD')):
                if k in r: o[v] = r[k]
            if 'tp' in r and (h <= 54 or 'APCP' in b54): o['APCP'] = r['tp'] + (b54['APCP'] if h > 54 else 0)
            if 'acpcp' in r and (p is None or 'acpcp' in res[p]): o['CONV'] = np.maximum(r['acpcp'] - (res[p]['acpcp'] if p else 0), 0)
            for k, v in (('csnow', 'CSNOW'), ('cfrzr', 'CFRZR')):        # share of the last 3 hours
                if k in r and (p is None or k in res[p]): o[v] = np.clip(2 * r[k] - res[p][k], 0, 1) if p else np.clip(r[k], 0, 1)
            if 'tp' in r and 'csnow' in r and (h <= 54 or 'SNOWW' in b54): o['SNOWW'] = r['tp'] * np.clip(r['csnow'], 0, 1) + (b54['SNOWW'] if h > 54 else 0)
        R_ = np.full((NS, len(RAIN) * 16), np.nan, np.float32); S_ = np.full((NS, len(SNOW) * 16), np.nan, np.float32); ok = 0
        for hi, h in enumerate(HOURS):
            got = {f: stats(A[h][f], f in MAXT) for f in set(RAIN + (SNOW if cold else [])) if f in A[h]}; ok += len(got)
            for L, M in ((RAIN, R_), (SNOW, S_)):
                for fi, f in enumerate(L):
                    if f in got:
                        for q in range(4): M[:, (hi * len(L) + fi) * 4 + q] = got[f][q]
        np.save(fr + '.tmp.npy', R_); os.replace(fr + '.tmp.npy', fr)
        if cold: np.save(fs + '.tmp.npy', S_); os.replace(fs + '.tmp.npy', fs)
        made += 1
        if made % 20 == 1: print(day, 'run', run, 'fields ok', ok, 'of', 4 * (len(set(RAIN + SNOW)) if cold else len(RAIN)), '| days', made, 'of', len(days), '| whole files read', WHOLE[0], round(time.time() - t0), 's', flush=True)
    print('done', K, N, round(time.time() - t0), 's', flush=True)
