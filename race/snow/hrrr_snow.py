# Snow race - NOAA HRRR 18 UTC run (public AWS archive; complete about 19:30 UTC, before NOAA's 18 UTC GFS MOS ~22 UTC).
# Cold season (Oct-Apr). Tonight 18-06 UTC: forecast hours 3, 6, 9, 12: precipitation and snow water accumulated since 18 UTC,
# categorical snow / freezing rain, percent frozen, temperature at 2 m, 925, 850, 700 mb (the elevation lines),
# 2 m dewpoint, composite reflectivity, snow depth on the ground.
# At each of 384 stations: the nearest grid point plus neighbourhoods of 3x3 (~9 km), 11x11 (~33 km), 31x31 (~93 km) points
# (multi-size Complexity). Usage: python3 hrrr_fog.py 2015 2016
import sys, os, datetime as dtm, numpy as np, requests, eccodes, time, pandas as pd
from concurrent.futures import ThreadPoolExecutor
Y0, Y1 = int(sys.argv[1]), int(sys.argv[2])
B = 'https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{d}/conus/hrrr.t18z.wrfsfcf{h:02d}.grib2'
ENV = [('APCP', 'surface'), ('WEASD_ACC', 'surface'), ('CSNOW', 'surface'), ('CFRZR', 'surface'), ('CPOFP', 'surface'), ('TMP', '2 m'),
       ('TMP', '925 mb'), ('TMP', '850 mb'), ('TMP', '700 mb'), ('DPT', '2 m'), ('REFC', 'entire'), ('SNOD', 'surface')]
ENV_H = [3, 6, 9, 12]; VIS_H = []
os.makedirs('hrrr_snow', exist_ok=True)
S = requests.Session(); S.mount('https://', requests.adapters.HTTPAdapter(pool_connections=24, pool_maxsize=24))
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
        rg = None
        acc = nm in ('APCP', 'WEASD_ACC'); nm0 = nm.replace('_ACC', '')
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
# station grid points (nearest by great-circle on the HRRR grid)
if not os.path.exists('fog_points.npz'):
    u = B.format(d='20190520', h=6); rg = ranges(u, [('TMP', '2 m')])[0]
    g = eccodes.codes_new_from_message(get(u, {'Range': f'bytes={rg[0]}-{rg[1]}'})); ny, nx = eccodes.codes_get(g, 'Ny'), eccodes.codes_get(g, 'Nx')
    la = eccodes.codes_get_array(g, 'latitudes').reshape(ny, nx); lo = eccodes.codes_get_array(g, 'longitudes').reshape(ny, nx); eccodes.codes_release(g)
    lo = ((lo + 180) % 360) - 180; st = pd.read_csv('stations.csv'); J = []; I = []
    from scipy.spatial import cKDTree
    def xyz(a, b): a, b = np.radians(a), np.radians(b); return np.column_stack([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)])
    tree = cKDTree(xyz(la.ravel(), lo.ravel())); _, k = tree.query(xyz(st.lat.values, st.lon.values))
    np.savez('fog_points.npz', j=k // nx, i=k % nx, ny=ny, nx=nx)
P = np.load('fog_points.npz'); PJ, PI = P['j'], P['i']; NS = len(PJ)
def stats(f, how):
    out = [f[PJ, PI]]
    for r in (1, 5, 15):
        vals = [f[max(j - r, 0):j + r + 1, max(i - r, 0):i + r + 1] for j, i in zip(PJ, PI)]
        out.append(np.array([(v.min() if how == 'min' and r < 15 else v.mean()) for v in vals], np.float32))
    return out
NENV = len(ENV) * len(ENV_H) * 4; NVIS = len(VIS_H) * 4
def fetch(d, h, want):
    url = B.format(d=d, h=h); rg = ranges(url, want)
    if rg is None: return None
    return [get(url, {'Range': f'bytes={r[0]}-{r[1]}'}) if r is not None else None for r in rg]
d = dtm.date(Y0, 1, 1); days = []
while d <= dtm.date(Y1, 12, 31):
    if d.month >= 10 or d.month <= 4: days.append(d)
    d += dtm.timedelta(days=1)
pool = ThreadPoolExecutor(8); t0 = time.time()
for k, day in enumerate(days):
    fn = f'hrrr_snow/{day:%Y%m%d}.npy'
    if os.path.exists(fn): continue
    ds = f'{day:%Y%m%d}'; out = np.full((NS, NENV + NVIS), np.nan, np.float32); ok = 0
    jobs = [(h, ENV) for h in ENV_H] + [(h, [('VIS', 'surface')]) for h in VIS_H]
    res = list(pool.map(lambda j: fetch(ds, j[0], j[1]), jobs))
    col = 0
    for (h, want), msgs in zip(jobs, res):
        for f_ in range(len(want)):
            if msgs is not None and msgs[f_] is not None:
                try:
                    v = decode(msgs[f_]); st4 = stats(-v if want[f_][0] in ('APCP', 'WEASD_ACC', 'REFC', 'CSNOW', 'CFRZR', 'CPOFP') else v, 'min' if want[f_][0] in ('APCP', 'WEASD_ACC', 'REFC', 'CSNOW', 'CFRZR', 'CPOFP') else 'mean')
                    if want[f_][0] in ('APCP', 'WEASD_ACC', 'REFC', 'CSNOW', 'CFRZR', 'CPOFP'): st4 = [-x for x in st4]
                    for q in range(4): out[:, col + q] = st4[q]
                    ok += 1
                except Exception: pass
            col += 4
    np.save(fn, out)
    if k % 30 == 0: print(day, 'fields ok', ok, 'of', len(ENV) * len(ENV_H) + len(VIS_H), round(time.time() - t0), 's', flush=True)
print('done', Y0, Y1, round(time.time() - t0), 's')
