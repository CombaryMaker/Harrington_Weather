# MULTI-GRADIENT ANALYSIS AND INTERACTING WIND CURRENTS (idea: Michael Hugh Harrington). Patent Pending. Plan: Weather_Multi_Gradient_Plan.txt
# Input: HRRR 18 UTC run, hours 8 and 11, as issued. Usage: python3 multi.py K N        writes mu/YYYYMMDD.npy;  names.json holds (group, name, size)
import sys, os, json, time, datetime as dtm, numpy as np
sys.path.insert(0, '/home/claude/ingr'); from concurrent.futures import ThreadPoolExecutor
from scipy.ndimage import gaussian_filter, uniform_filter, map_coordinates, distance_transform_edt, label
import ingr as I
LV = (10, 925, 850, 700, 500, 250)
I.F = {**{f'T{p}': ('TMP', f'{p} mb') for p in (925, 850, 700, 500)}, **{f'D{p}': ('DPT', f'{p} mb') for p in (925, 850, 700, 500)}, **{f'{c}{p}': (n, '10 m above' if p == 10 else f'{p} mb') for p in LV for c, n in (('U', 'UGRD'), ('V', 'VGRD'))},
       'T2': ('TMP', '2 m above'), 'D2': ('DPT', '2 m above'), 'Z850': ('HGT', '850 mb'), 'Z700': ('HGT', '700 mb'), 'Z500': ('HGT', '500 mb'), 'W': ('DZDT', '0.5-0.8'), 'ZS': ('HGT', 'surface')}
CJ, CI, DX = I.CJ, I.CI, I.DX; KM = DX / 1000; sm = lambda f, s=2.0: gaussian_filter(np.nan_to_num(f), s); LAT = np.radians(np.linspace(22.5, 50.5, 211))[:, None]; COR = 2 * 7.292e-5 * np.sin(LAT)
def ang(u1, v1, u2, v2): return (np.degrees(np.arctan2(u2, v2) - np.arctan2(u1, v1)) + 180) % 360 - 180            # + = turns to the right
def ridge(gy, gx, thr):
    """lines where a change is sharper than on both sides of it"""
    m = np.hypot(gy, gx); ny, nx = gy / (m + 1e-9), gx / (m + 1e-9); jj, ii = np.indices(m.shape).astype(float); a, b = (map_coordinates(m, [jj + s * ny, ii + s * nx], order=1, mode='nearest') for s in (1.5, -1.5)); return (m >= a) & (m >= b) & (m > thr), m
def feats(X):
    O = {g: {} for g in 'ABD'}; T = {10: X['T2'] - 273.15, **{p: X[f'T{p}'] - 273.15 for p in (925, 850, 700, 500)}}; D = {10: X['D2'] - 273.15, **{p: X[f'D{p}'] - 273.15 for p in (925, 850, 700, 500)}}; D = {p: np.minimum(D[p], T[p]) for p in D}
    P = {10: 1013.25 * (1 - 2.2558e-5 * X['ZS']) ** 5.2559, 925: 925., 850: 850., 700: 700., 500: 500.}; TH = {p: sm((T[p] + 273.15) * (1000 / P[p]) ** 0.286) for p in T}; Q = {p: sm(622 * I.es(D[p]) / (P[p] - 0.378 * I.es(D[p]))) for p in T}; U, V = {p: sm(X[f'U{p}'], 1.5) for p in LV}, {p: sm(X[f'V{p}'], 1.5) for p in LV}
    gT, gQ = {p: I.grad(TH[p]) for p in T}, {p: I.grad(Q[p]) for p in T}; RT, RQ, stack = {}, {}, 0
    # A. boundaries
    for p in (10, 925, 850, 700, 500):
        k = 1e5                                                                                  # per 100 km
        rt, mt = ridge(gT[p][0] * k, gT[p][1] * k, 1.2); rq, mq = ridge(gQ[p][0] * k, gQ[p][1] * k, 0.8); wy, wx = I.grad(np.hypot(U[p], V[p])); rw, mw = ridge(wy * k, wx * k, 4.0); al = rt | rq | rw; RT[p], RQ[p] = rt, rq
        lt, n = label(al, np.ones((3, 3))); d1 = distance_transform_edt(~al, return_indices=True); near = lt[tuple(d1[1])]
        d2 = np.full(al.shape, 60.0); 
        jj, ii = np.round(CJ).astype(int), np.round(CI).astype(int); own = near[jj, ii]; ds = np.empty((len(jj), 2)); an = np.zeros(len(jj)); cnt = np.zeros(len(jj)); yy, xx = np.nonzero(al); ll = lt[yy, xx]; gy, gx = gT[p]
        for s in range(len(jj)):
            r = np.hypot(yy - jj[s], xx - ii[s]); w = r < 27                                      # within 400 km
            if not w.any(): ds[s] = 27, 27; continue
            a = r[w]; q = a.argmin(); o = ll[w] != ll[w][q]; ds[s] = a[q], a[o].min() if o.any() else 27; cnt[s] = len(np.unique(ll[w]))
            if o.any(): z = np.nonzero(o)[0][a[o].argmin()]; i1, i2 = np.nonzero(w)[0][[q, z]]; v1, v2 = (np.array([gy[yy[i], xx[i]], gx[yy[i], xx[i]]]) for i in (i1, i2)); an[s] = np.degrees(np.arccos(np.clip(v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-12), -1, 1)))
        O['A'].update({f'first boundary {p}': ds[:, 0] * KM, f'second boundary {p}': ds[:, 1] * KM, f'angle between them {p}': an, f'boundaries within 400 km {p}': cnt, f'temperature change {p}': mt, f'moisture change {p}': mq, f'wind change {p}': mw})
        O['A'][f'temperature and moisture lined up {p}'] = (gT[p][0] * gQ[p][0] + gT[p][1] * gQ[p][1]) * 1e10; O['A'][f'temperature and moisture crossing {p}'] = (gT[p][1] * gQ[p][0] - gT[p][0] * gQ[p][1]) * 1e10; stack = stack + (distance_transform_edt(~al) < 5)
    O['A']['heights with a boundary here'] = stack; adv = {p: -(U[p] * gT[p][1] + V[p] * gT[p][0]) * 10800 for p in T}
    for a, b in ((10, 850), (925, 700), (850, 500)): O['A'][f'layer squeezed or stretched {a}-{b}'] = adv[b] - adv[a]; O['A'][f'changes agree {a}-{b}'] = (gT[a][0] * gT[b][0] + gT[a][1] * gT[b][1]) * 1e10; O['A'][f'warmth above {a}-{b}'] = TH[b] - TH[a]
    # B. currents
    sp = {p: np.hypot(U[p], V[p]) for p in LV}; turn = [ang(U[a], V[a], U[b], V[b]) * np.minimum(np.minimum(sp[a], sp[b]) / 3, 1) for a, b in zip(LV, LV[1:])]
    for (a, b), t in zip(zip(LV, LV[1:]), turn): O['B'][f'turn {a}-{b}'] = t; O['B'][f'speed step {a}-{b}'] = np.hypot(U[b] - U[a], V[b] - V[a])
    at = np.abs(np.array(turn)); O['B'].update({'sharpest turn': at.max(0), 'all turns together': at.sum(0), 'net turn': np.sum(turn, 0), 'layers blowing against each other': (at > 90).sum(0), 'layers crossing': (at > 45).sum(0)}); dv = {}
    for p in LV: dv[p] = (I.grad(U[p])[1] + I.grad(V[p])[0]) * 1e5; O['B'][f'spreading {p}'] = dv[p]
    for p in (850, 700, 500): zy, zx = I.grad(sm(X[f'Z{p}'], 3)); ug, vg = -9.81 / COR * zy, 9.81 / COR * zx; ua, va = U[p] - ug, V[p] - vg; O['B'][f'wind off the pressure lines {p}'] = np.hypot(ua, va); O['B'][f'toward low pressure {p}'] = -(U[p] * zx + V[p] * zy) / (np.hypot(zx, zy) + 1e-6); O['B'][f'pressure slope {p}'] = np.hypot(zx, zy) * 1e5
    O['B']['low jet'] = np.maximum(sp[925], sp[850]); O['B']['low jet over ground wind'] = O['B']['low jet'] - sp[10]; O['B']['high jet'] = sp[250]
    # D. combinations
    rh = {p: 100 * I.es(D[p]) / I.es(T[p]) for p in (850, 700)}; O['D'].update({'lift in moist air': X['W'] * 100 * np.clip((rh[700] - 60) / 40, 0, 1), 'gathering below, spreading above': dv[250] - (dv[925] + dv[850]) / 2, 'moisture gathering': -(dv[925] * Q[925] + dv[850] * Q[850]),
        'moisture across the boundary 850': (U[850] * gT[850][1] + V[850] * gT[850][0]) / (np.hypot(*gT[850]) + 1e-9) * Q[850], 'low jet meets boundary': O['B']['low jet'] * np.hypot(*gT[850]) * 1e5, 'warm air over ground boundary': adv[850] * np.hypot(*gT[10]) * 1e5, 'turning in moist air': O['B']['all turns together'] * rh[850] / 100, 'jets crossing': np.abs(ang(U[850], V[850], U[250], V[250]))})
    return O
def table(X):
    O = feats(X); N, R = [], []
    for g in O:
        for n, a in O[g].items():
            a = np.nan_to_num(np.asarray(a, float), posinf=0, neginf=0)
            if a.ndim == 1: N.append((g, n, 'station')); R.append(a)
            else:
                for s, b in (('near', uniform_filter(a, 3)), ('wide', uniform_filter(a, 15))): N.append((g, n, s)); R.append(map_coordinates(b, [CJ, CI], order=1, mode='nearest'))
    return N, np.stack(R, 1).astype(np.float32)
if __name__ == '__main__':
    K, N = int(sys.argv[1]), int(sys.argv[2]); os.makedirs('mu', exist_ok=True); D = [dtm.date(2020, 1, 1) + dtm.timedelta(k) for k in range(2192)][::-1][K::N]; D.sort(key=lambda d: 4 < d.month < 10)
    if os.environ.get('DAYS'): D = [dtm.date.fromisoformat(x) for x in os.environ['DAYS'].split(',')]
    ex = ThreadPoolExecutor(14); t0 = time.time(); n = 0
    for d in D:
        f = f'mu/{d:%Y%m%d}.npy'
        if os.path.exists(f): continue
        A = [I.hour(d, h, ex) for h in (8, 11)]
        if any(x is None for x in A): print(d, 'missing', flush=True); continue
        nm, a = table(A[0]); _, b = table(A[1]); np.save(f, np.concatenate([(a + b) / 2, b - a], 1)); n += 1
        if not os.path.exists('names.json'): json.dump(nm + [('C', x[1], x[2]) for x in nm], open('names.json', 'w'))
        if n % 50 == 1: print(d, n, 'of', len(D), round(time.time() - t0), 's', flush=True)
    print('done', flush=True)
