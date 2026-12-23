# TWO DAYS AHEAD: NOAA HRRR forecasts at the stations, from the public AWS archive.
# Michael Hugh Harrington (Sets, Cascades, Multi-Line, multi-size Complexity). Patent Pending. Measured values only.
# License: LICENSE.txt (free for weather-related use). The tutorial with every step in words: https://michaelharrington.com/climate.html
# For the evening 00-06 UTC that follows date D: the 18 UTC run of date D-1, hours 27, 30, 33, 36. Rain and snow water are counted from
# hour 24 (hour h minus hour 24, on the grid, before the neighbourhoods are taken). Files are named by date D:
#     day2/hrrr_rain/YYYYMMDD.npy   7 fields x 4 hours x 4 sizes, all year        day2/hrrr_snow/YYYYMMDD.npy   12 fields, October to April
# Sizes: the nearest grid point, then 3x3 (~9 km), 11x11 (~33 km) and 31x31 (~93 km) points around it (hrrr_points.npz holds the points).
# Usage: python3 hrrr_day2.py K N        (worker K of N takes every N-th day; finished days are skipped)
import sys, os, datetime as dtm, numpy as np, requests, eccodes, time
from concurrent.futures import ThreadPoolExecutor
K, N = int(sys.argv[1]), int(sys.argv[2])
B = 'https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{d}/conus/hrrr.t18z.wrfsfcf{h:02d}.grib2'
RAIN = [('APCP', 'surface'), ('PWAT', 'entire'), ('CAPE', 'surface'), ('REFC', 'entire'), ('DPT', '2 m'), ('UGRD', '10 m'), ('VGRD', '10 m')]
SNOW = [('APCP', 'surface'), ('WEASD_ACC', 'surface'), ('CSNOW', 'surface'), ('CFRZR', 'surface'), ('CPOFP', 'surface'), ('TMP', '2 m'),
        ('TMP', '925 mb'), ('TMP', '850 mb'), ('TMP', '700 mb'), ('DPT', '2 m'), ('REFC', 'entire'), ('SNOD', 'surface')]
MAXT = {'APCP', 'WEASD_ACC', 'REFC', 'CSNOW', 'CFRZR', 'CPOFP', 'CAPE'}      # strongest value nearby at 9 and 33 km, mean at 93 km (as overnight)
HOURS = [27, 30, 33, 36]; BASE = 24
os.makedirs('day2/hrrr_rain', exist_ok=True); os.makedirs('day2/hrrr_snow', exist_ok=True)
S = requests.Session(); S.mount('https://', requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=32))
def get(url, hdr=None):
    for a in range(4):
        try:
            r = S.get(url, headers=hdr, timeout=90)
            if r.status_code == 404: return None
            r.raise_for_status(); return r.content
        except Exception: time.sleep(2 * (a + 1))
    return None
def ranges(url, want):
    idx = get(url + '.idx')
    if idx is None: return None
    rows = [l.split(':') for l in idx.decode().strip().split('\n')]; out = []
    for nm, lv in want:
        rg = None; acc = nm in ('APCP', 'WEASD_ACC'); nm0 = nm.replace('_ACC', '')
        for i, r in enumerate(rows):
            if len(r) <= 5: continue
            acc_ok = (r[5].startswith('0-') and 'acc' in r[5]) if acc else ('acc' not in r[5])
            if r[3] == nm0 and r[4].startswith(lv) and 'max' not in r[5] and 'ave' not in r[5] and acc_ok:
                rg = (int(r[1]), int(rows[i + 1][1]) - 1 if i + 1 < len(rows) else ''); break
        out.append(rg)
    return out
def decode(m):
    g = eccodes.codes_new_from_message(m); ny, nx = eccodes.codes_get(g, 'Ny'), eccodes.codes_get(g, 'Nx')
    v = eccodes.codes_get_values(g).reshape(ny, nx).astype(np.float32); eccodes.codes_release(g); return v
P = np.load('hrrr_points.npz'); PJ, PI = P['j'], P['i']; NS = len(PJ)
WIN = {r: [(slice(max(j - r, 0), j + r + 1), slice(max(i - r, 0), i + r + 1)) for j, i in zip(PJ, PI)] for r in (1, 5, 15)}
def stats(f, mx):
    out = [f[PJ, PI]]
    for r in (1, 5, 15):
        out.append(np.array([(f[a, b].max() if (mx and r < 15) else f[a, b].mean()) for a, b in WIN[r]], np.float32))
    return out
def fetch(d, h, want):
    url = B.format(d=d, h=h); rg = ranges(url, want)
    if rg is None: return None
    return [get(url, {'Range': f'bytes={r[0]}-{r[1]}'}) if r is not None else None for r in rg]
days = []; d = dtm.date(2018, 7, 13)
while d <= dtm.date(2025, 12, 31): days.append(d); d += dtm.timedelta(days=1)
days = days[K::N]; pool = ThreadPoolExecutor(10); t0 = time.time(); made = 0
for k, day in enumerate(days):
    cold = day.month >= 10 or day.month <= 4
    fr = f'day2/hrrr_rain/{day:%Y%m%d}.npy'; fs = f'day2/hrrr_snow/{day:%Y%m%d}.npy'
    if os.path.exists(fr) and (not cold or os.path.exists(fs)): continue
    run = f'{day - dtm.timedelta(days=1):%Y%m%d}'
    want = list(dict.fromkeys(RAIN + (SNOW if cold else [])))                # the fields of this day, each once
    base_want = [('APCP', 'surface')] + ([('WEASD_ACC', 'surface')] if cold else [])
    res = list(pool.map(lambda j: fetch(run, j[0], j[1]), [(BASE, base_want)] + [(h, want) for h in HOURS]))
    base = {}
    if res[0] is not None:
        for f_, m in zip(base_want, res[0]):
            if m is not None:
                try: base[f_[0]] = decode(m)
                except Exception: pass
    R_ = np.full((NS, len(RAIN) * 4 * 4), np.nan, np.float32); S_ = np.full((NS, len(SNOW) * 4 * 4), np.nan, np.float32); ok = 0
    for hi, (h, msgs) in enumerate(zip(HOURS, res[1:])):
        got = {}
        for f_, m in zip(want, msgs or []):
            if m is None: continue
            try:
                v = decode(m)
                if f_[0] in ('APCP', 'WEASD_ACC'):
                    if f_[0] not in base: continue                           # no hour-24 value: this amount cannot be counted
                    v = np.maximum(v - base[f_[0]], 0.0)
                got[f_] = stats(v, f_[0] in MAXT); ok += 1
            except Exception: pass
        if all(f_ in got for f_ in RAIN):                                    # the rain file needs every field of the hour, as overnight
            for fi, f_ in enumerate(RAIN):
                for q in range(4): R_[:, (hi * len(RAIN) + fi) * 4 + q] = got[f_][q]
        if cold:
            for fi, f_ in enumerate(SNOW):
                if f_ in got:
                    for q in range(4): S_[:, (hi * len(SNOW) + fi) * 4 + q] = got[f_][q]
    np.save(fr + '.tmp.npy', R_); os.replace(fr + '.tmp.npy', fr)
    if cold: np.save(fs + '.tmp.npy', S_); os.replace(fs + '.tmp.npy', fs)
    made += 1
    if made % 20 == 1: print(day, 'run', run, 'fields ok', ok, 'of', len(want) * 4, '| days done here', made, 'of', len(days), round(time.time() - t0), 's', flush=True)
print('done', K, N, round(time.time() - t0), 's', flush=True)
