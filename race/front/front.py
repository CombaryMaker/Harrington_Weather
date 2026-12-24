# TILTED FRONTS. The front does not stand upright: at each height it sits in another place. For every station and evening this finds the front (the sharpest
# change from cold to warm air) near the ground and at 925, 850 and 700 mb, along the line that runs from cold to warm air through the station, and measures how
# far the front aloft leads or trails the one at the ground, how steep it leans, and how each part moves. Idea: Michael Hugh Harrington. Patent Pending.
# Input: NOAA HRRR 18 UTC run, hours 6 and 12 (as issued). Measured model fields only. Usage: python3 front.py K N       writes fr/YYYYMMDD.npy
import sys, os, time, datetime as dtm, numpy as np, requests, eccodes
from concurrent.futures import ThreadPoolExecutor
from scipy.ndimage import gaussian_filter, map_coordinates
K, N = int(sys.argv[1]), int(sys.argv[2]); S = requests.Session(); S.mount('https://', requests.adapters.HTTPAdapter(pool_connections=24, pool_maxsize=24))
B = 'https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{:%Y%m%d}/conus/hrrr.t18z.wrfsfcf{:02d}.grib2'; P = np.load('points.npz'); C = 5; CJ, CI = (P['j'] - 2) / C, (P['i'] - 2) / C; NS = len(CJ)
F = [('TMP', '2 m above'), ('TMP', '925 mb'), ('TMP', '850 mb'), ('TMP', '700 mb'), ('UGRD', '10 m above'), ('VGRD', '10 m above'), ('UGRD', '925 mb'), ('VGRD', '925 mb'), ('UGRD', '850 mb'), ('VGRD', '850 mb'), ('UGRD', '700 mb'), ('VGRD', '700 mb')]
Z = np.array([0.0, 0.75, 1.5, 3.0])                                                       # nominal heights above sea level, km (surface taken as 0)
s_ = np.arange(-400, 401, 25.0); STEP = 3.0 * C                                             # km along the line; km per coarse cell
def get(u, a=None, b=''):
    for k in range(5):
        try:
            r = S.get(u, headers={} if a is None else {'Range': f'bytes={a}-{b}'}, timeout=90)
            if r.status_code == 404: return None
            r.raise_for_status(); return r.content
        except Exception: time.sleep(2 * (k + 1))
def field(u, r):
    m = get(u, *r)
    if m is None or m[:4] != b'GRIB': return None
    g = eccodes.codes_new_from_message(m); v = eccodes.codes_get_values(g).reshape(1059, 1799); eccodes.codes_release(g)
    return gaussian_filter(v[:1055, :1795].reshape(211, C, 359, C).mean((1, 3)), 2.0).astype(np.float32)
def hour(d, h, ex):
    u = B.format(d, h); i = get(u + '.idx')
    if i is None: return None
    L = [x.split(':') for x in i.decode().strip().split('\n')]; R = []
    for nm, lv in F:
        q = [k for k, x in enumerate(L) if len(x) > 5 and x[3] == nm and x[4].startswith(lv) and 'max' not in x[5] and 'ave' not in x[5]]
        if not q: return None
        R.append((int(L[q[0]][1]), int(L[q[0] + 1][1]) - 1))
    X = list(ex.map(lambda r: field(u, r), R)); return None if any(x is None for x in X) else X
def at(f, j, i): return map_coordinates(f, [j, i], order=1, mode='nearest')
def feats(V):
    T, W = V[:4], [(V[4 + 2 * k], V[5 + 2 * k]) for k in range(4)]; G = [np.gradient(t, STEP / 100.0) for t in T]             # K per 100 km, (north, east)
    g = [np.stack([at(a, CJ, CI) for a in q]) for q in G]; n = sum(g[k] / np.maximum(np.hypot(*g[k]), 0.05) for k in (1, 2)); n = n / np.maximum(np.hypot(*n), 1e-3)      # unit vector from cold to warm
    jj, ii = CJ[:, None] + n[0][:, None] * s_ / STEP, CI[:, None] + n[1][:, None] * s_ / STEP; pos, stg = [], []
    for t in T:
        p = at(t, jj, ii); d = np.gradient(p, 0.25, axis=1); d = d - 0.004 * np.abs(s_); k = d.argmax(1); pos.append(s_[k]); stg.append(d[np.arange(NS), k])   # a slight pull to the nearer front; per 100 km
    pos, stg = np.array(pos), np.array(stg); lean = pos[1:] - pos[0]                                                                       # + = the front aloft lies on the warm side of the ground front
    w = np.array([[at(a, CJ, CI) for a in q] for q in W]); adv = np.array([-(w[k][1] * g[k][0] + w[k][0] * g[k][1]) * 0.036 for k in range(4)])          # K per hour
    un = np.array([w[k][1] * n[0] + w[k][0] * n[1] for k in range(4)]); tt = np.array([at(t, CJ, CI) for t in T]) - 273.15
    turn = np.array([(np.degrees(np.arctan2(w[k][0], w[k][1]) - np.arctan2(w[0][0], w[0][1])) + 180) % 360 - 180 for k in (1, 2, 3)])        # + = wind turns to the right with height (warm air coming)
    steep = np.degrees(np.arctan2(Z[1:, None], np.maximum(np.abs(lean), 12.5)))
    return np.concatenate([pos, stg, lean, steep, adv, un, np.array([np.hypot(*q) for q in g]), turn, tt, np.maximum(tt[1], tt[2])[None] - tt[:1]])
NAMES = [f'{a} {l}' for a, ls in (('front position', 4), ('front strength', 4), ('lean', 3), ('steepness', 3), ('temperature change by wind', 4), ('wind toward warm side', 4), ('gradient', 4), ('wind turning', 3), ('temperature', 4), ('warm nose', 1)) for l in (['ground', '925', '850', '700'][4 - ls if ls < 4 and ls > 1 else 0:][:ls])]
if __name__ == '__main__':
    os.makedirs('fr', exist_ok=True); days = os.environ['DAYS'].replace('-', '').split(',') if os.environ.get('DAYS') else [x for x in sorted(f[:8] for f in os.listdir('../wx5/hrrr_night') if f.endswith('.npy'))][::-1][K::N]; ex = ThreadPoolExecutor(12); t0 = time.time(); n = 0
    for x in days:
        f = f'fr/{x}.npy'
        if os.path.exists(f): continue
        d = dtm.datetime.strptime(x, '%Y%m%d'); A = [hour(d, h, ex) for h in (6, 12)]
        if any(q is None for q in A): print(x, 'missing', flush=True); continue
        a, b = feats(A[0]), feats(A[1]); np.save(f, np.concatenate([a, b, (b - a)[:11]]).T.astype(np.float32)); n += 1
        if n % 50 == 1: print(x, n, 'of', len(days), round(time.time() - t0), 's', flush=True)
    print('done', flush=True)
