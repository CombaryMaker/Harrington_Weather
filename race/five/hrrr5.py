# Heat / humidity / thunderstorm / cold / freezing-rain races - NOAA HRRR forecasts at the stations (public AWS archive).
# Design: Michael Hugh Harrington (multi-size Complexity). Patent Pending. Measured values only.
#   pm    : HRRR 12 UTC run (complete about 13:15 UTC, before NOAA's 12 UTC GFS MOS, out about 16-17 UTC), May-September.
#           This afternoon 18-00 UTC = forecast hours 6-12 (hour 3 = 15 UTC for the morning-to-afternoon flows).
#   night : HRRR 18 UTC run (complete about 19:30 UTC, before NOAA's 18 UTC GFS MOS, out about 22 UTC), October-April.
#           Tonight 00-09 UTC = forecast hours 6-15 (hours 16-18 only for NOAA's own HRRR opponent, where issued).
# At each of 384 stations: the nearest grid point plus neighbourhoods of 3x3 (~9 km), 11x11 (~33 km), 31x31 (~93 km) points.
# Usage: python3 hrrr5.py pm|night K N      (worker K of N takes every N-th day; finished days are skipped)
import sys, os, json, datetime as dtm, numpy as np, requests, eccodes, time, pandas as pd
from concurrent.futures import ThreadPoolExecutor
SET = sys.argv[1]; K, N = int(sys.argv[2]), int(sys.argv[3])
T2, TD, U, V = ('TMP', '2 m'), ('DPT', '2 m'), ('UGRD', '10 m'), ('VGRD', '10 m')
CFG = {
    'pm': dict(run=12, months=(5, 6, 7, 8, 9), blocks=[
        ([3], [T2, TD, ('TCDC', 'entire'), ('CAPE', 'surface'), ('PWAT', 'entire')]),
        ([6, 9, 12], [T2, TD, U, V, ('GUST', 'surface'), ('TCDC', 'entire'), ('HPBL', 'surface'), ('PWAT', 'entire'), ('CAPE', 'surface'),
                      ('CIN', 'surface'), ('REFC', 'entire'), ('TMP', '850 mb'), ('DSWRF', 'surface'), ('MSTAV', '0 m'), ('APCP', 'surface'), ('LTNG', '')]),
        ([7, 8, 10, 11], [T2, TD, ('REFC', 'entire')])]),
    'night': dict(run=18, months=(10, 11, 12, 1, 2, 3, 4), blocks=[
        ([6, 9, 12, 15], [T2, TD, U, V, ('GUST', 'surface'), ('TCDC', 'entire'), ('APCP', 'surface'), ('CSNOW', 'surface'), ('CFRZR', 'surface'),
                          ('CICEP', 'surface'), ('CPOFP', 'surface'), ('TMP', '925 mb'), ('TMP', '850 mb'), ('TMP', '700 mb'), ('REFC', 'entire'),
                          ('SNOD', 'surface'), ('TMP', 'surface')]),
        ([7, 8, 10, 11], [('CFRZR', 'surface')]),
        ([13, 14, 16, 17, 18], [T2, U, V])]),
    # station memory of the cold forecast: only the fields it needs, for many past days
    'nightmem': dict(run=18, months=(10, 11, 12, 1, 2, 3, 4), blocks=[([12, 13, 14, 15, 16, 17, 18], [T2, U, V])]),
    # heat version 2: the start of the 12 UTC run (hour 0) and more elevation layers
    'pm2': dict(run=12, months=(5, 6, 7, 8, 9), blocks=[
        ([0], [T2, TD]),
        ([6, 9, 12], [('TMP', '925 mb'), ('TMP', '700 mb'), ('DPT', '850 mb'), ('DPT', '925 mb'), ('UGRD', '850 mb'), ('VGRD', '850 mb')])]),
    # heat version 2: the earlier runs of the same morning, for the same afternoon hours (18, 21, 00 UTC and 18, 21 UTC)
    'lag09': dict(run=9, months=(5, 6, 7, 8, 9), blocks=[([9, 12, 15], [T2, TD])]),
    'lag06': dict(run=6, months=(5, 6, 7, 8, 9), blocks=[([12, 15], [T2, TD])]),
}[SET]
NAME = {T2: 'T2', TD: 'Td2', U: 'U10', V: 'V10', ('GUST', 'surface'): 'GUST', ('TCDC', 'entire'): 'TCDC', ('HPBL', 'surface'): 'HPBL',
        ('PWAT', 'entire'): 'PWAT', ('CAPE', 'surface'): 'CAPE', ('CIN', 'surface'): 'CIN', ('REFC', 'entire'): 'REFC', ('TMP', '850 mb'): 'T850',
        ('DSWRF', 'surface'): 'DSWRF', ('MSTAV', '0 m'): 'MSTAV', ('APCP', 'surface'): 'APCP', ('LTNG', ''): 'LTNG', ('CSNOW', 'surface'): 'CSNOW',
        ('CFRZR', 'surface'): 'CFRZR', ('CICEP', 'surface'): 'CICEP', ('CPOFP', 'surface'): 'CPOFP', ('TMP', '925 mb'): 'T925',
        ('TMP', '700 mb'): 'T700', ('SNOD', 'surface'): 'SNOD', ('TMP', 'surface'): 'TSFC',
        ('DPT', '850 mb'): 'Td850', ('DPT', '925 mb'): 'Td925', ('UGRD', '850 mb'): 'U850', ('VGRD', '850 mb'): 'V850'}
MAXTYPE = {'REFC', 'APCP', 'LTNG', 'CSNOW', 'CFRZR', 'CICEP', 'CPOFP', 'GUST'}     # strongest value nearby (9, 33 km); mean at 93 km
LAYOUT = []                                                                      # (hour, name); 4 columns each (point, 9, 33, 93 km)
for hours, want in CFG['blocks']:
    for h in hours:
        for w in want: LAYOUT.append((h, NAME[w]))
        if U in want: LAYOUT.append((h, 'WSPD'))                                 # 10 m wind speed, computed on the grid from U and V
COL = {hn: 4 * k for k, hn in enumerate(LAYOUT)}; NCOL = 4 * len(LAYOUT)
OUT = f'hrrr_{SET}'; os.makedirs(OUT, exist_ok=True)
json.dump([[h, n] for h, n in LAYOUT], open(f'{OUT}_layout.json', 'w'))
B = 'https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{d}/conus/hrrr.t%02dz.wrfsfcf{h:02d}.grib2' % CFG['run']
S = requests.Session(); S.mount('https://', requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=32))
class Transient(Exception): pass
def get(url, hdr=None):
    for a in range(5):
        try:
            r = S.get(url, headers=hdr, timeout=90)
            if r.status_code == 404: return None
            r.raise_for_status(); return r.content
        except Exception: time.sleep(2 * (a + 1))
    raise Transient(url)
def ranges(url, want):
    idx = get(url + '.idx')
    if idx is None: return None
    rows = [l.split(':') for l in idx.decode().strip().split('\n')]; out = []
    for nm, lv in want:
        rg = None; acc = nm == 'APCP'
        for i, r in enumerate(rows):
            if len(r) <= 5: continue
            acc_ok = (r[5].startswith('0-') and 'acc' in r[5]) if acc else ('acc' not in r[5])
            if r[3] == nm and r[4].startswith(lv) and 'max' not in r[5] and 'ave' not in r[5] and acc_ok:
                rg = (int(r[1]), int(rows[i + 1][1]) - 1 if i + 1 < len(rows) else ''); break
        out.append(rg)
    return out
def decode(m):
    g = eccodes.codes_new_from_message(m); ny, nx = eccodes.codes_get(g, 'Ny'), eccodes.codes_get(g, 'Nx')
    v = eccodes.codes_get_values(g).reshape(ny, nx).astype(np.float32); eccodes.codes_release(g); return v
if not os.path.exists('points.npz'):
    u = 'https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.20190520/conus/hrrr.t18z.wrfsfcf06.grib2'; rg = ranges(u, [T2])[0]
    g = eccodes.codes_new_from_message(get(u, {'Range': f'bytes={rg[0]}-{rg[1]}'})); ny, nx = eccodes.codes_get(g, 'Ny'), eccodes.codes_get(g, 'Nx')
    la = eccodes.codes_get_array(g, 'latitudes').reshape(ny, nx); lo = eccodes.codes_get_array(g, 'longitudes').reshape(ny, nx); eccodes.codes_release(g)
    lo = ((lo + 180) % 360) - 180; st = pd.read_csv('stations.csv')
    from scipy.spatial import cKDTree
    def xyz(a, b): a, b = np.radians(a), np.radians(b); return np.column_stack([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)])
    tree = cKDTree(xyz(la.ravel(), lo.ravel())); _, k = tree.query(xyz(st.lat.values, st.lon.values))
    np.savez('points.tmp.npz', j=k // nx, i=k % nx, ny=ny, nx=nx); os.replace('points.tmp.npz', 'points.npz')
P = np.load('points.npz'); PJ, PI, NY, NX = P['j'], P['i'], int(P['ny']), int(P['nx']); NS = len(PJ)
IDX = []
for r in (0, 1, 5, 15):
    dj, di = np.meshgrid(np.arange(-r, r + 1), np.arange(-r, r + 1), indexing='ij')
    IDX.append(np.clip(PJ[:, None] + dj.ravel()[None], 0, NY - 1) * NX + np.clip(PI[:, None] + di.ravel()[None], 0, NX - 1))
def stats(f, name):
    fr = f.ravel(); mx = name in MAXTYPE
    return [fr[IDX[0]][:, 0], (fr[IDX[1]].max(1) if mx else fr[IDX[1]].mean(1)), (fr[IDX[2]].max(1) if mx else fr[IDX[2]].mean(1)), fr[IDX[3]].mean(1)]
days = []; d = dtm.date(2015, 1, 1)
while d <= dtm.date(2025, 12, 31):
    if d.month in CFG['months']: days.append(d)
    d += dtm.timedelta(days=1)
days = days[K::N]; pool = ThreadPoolExecutor(24); t0 = time.time(); done = 0
JOBS = [(h, want) for hours, want in CFG['blocks'] for h in hours]
for k, day in enumerate(days):
    fn = f'{OUT}/{day:%Y%m%d}.npy'
    if os.path.exists(fn): continue
    ds = f'{day:%Y%m%d}'; out = np.full((NS, NCOL), np.nan, np.float32); ok = 0
    try:
        rgs = list(pool.map(lambda j: ranges(B.format(d=ds, h=j[0]), j[1]), JOBS))
        tasks = [(h, w, rg) for (h, want), rg_ in zip(JOBS, rgs) if rg_ is not None for w, rg in zip(want, rg_) if rg is not None]
        msgs = list(pool.map(lambda t: get(B.format(d=ds, h=t[0]), {'Range': f'bytes={t[2][0]}-{t[2][1]}'}), tasks))
    except Transient as e:
        print('transient failure, day left for the next pass', ds, flush=True); continue
    uv = {}
    for (h, w, rg), m in zip(tasks, msgs):
        if m is None: continue
        try: v = decode(m)
        except Exception: continue
        nm = NAME[w]; c = COL[(h, nm)]
        for q, x in enumerate(stats(v, nm)): out[:, c + q] = x
        ok += 1
        if w in (U, V):
            uv.setdefault(h, {})[w] = v
            if len(uv[h]) == 2:
                c = COL[(h, 'WSPD')]
                for q, x in enumerate(stats(np.hypot(uv[h][U], uv[h][V]), 'WSPD')): out[:, c + q] = x
                del uv[h]
    np.save(fn + '.tmp.npy', out); os.replace(fn + '.tmp.npy', fn); done += 1
    if done % 20 == 1: print(day, 'fields ok', ok, 'of', sum(len(w) for h, w in JOBS), '| days done', done, round(time.time() - t0), 's', flush=True)
print('done', SET, K, N, 'days', done, round(time.time() - t0), 's')
