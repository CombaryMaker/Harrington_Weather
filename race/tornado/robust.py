from tl import *; import json, csv, io, os
z = np.load('final_any.npz'); ids = z['ids']; NM = list(z['names']); yi = yr[ids]; T = json.load(open('nado_times.json')); late = np.array([(lambda d: (T.get(str(d)) is None) or T[str(d)] >= f'{d} 13:00:00')(dtm.date.fromordinal(int(day[a]))) for a in ids])
import pyproj; P_ = pyproj.Proj(proj='lcc', lat_1=38.5, lat_2=38.5, lat_0=38.5, lon_0=-97.5, R=6371229); PX, PY = P_(B['lon'], B['lat']); IX = {int(day[a]): k for k, a in enumerate(ids)}; Y2 = np.zeros((len(ids), n), bool)
def mark(k, a, b): L = np.array([P_(*a), P_(*b)]); v = L[1] - L[0]; t = np.clip(((PX - L[0, 0]) * v[0] + (PY - L[0, 1]) * v[1]) / max(v @ v, 1), 0, 1); Y2[k] |= np.hypot(PX - L[0, 0] - t * v[0], PY - L[0, 1] - t * v[1]) <= 40234
for r in csv.DictReader(open('torn_1950_2025.csv')):
    if int(r['yr']) < 2022 or float(r['slat']) == 0: continue
    t = dtm.datetime.fromisoformat(r['date'] + ' ' + r['time']) + dtm.timedelta(hours=6); k = IX.get((t - dtm.timedelta(hours=12)).date().toordinal())
    if k is None or t.hour == 12: continue
    a = (float(r['slon']), float(r['slat'])); b = (float(r['elon']), float(r['elat'])); mark(k, a, a if b[0] == 0 else b)
for a, k in IX.items():
    d = dtm.date.fromordinal(a)
    if d.year == 2026:
        for r in csv.DictReader(io.StringIO(open(f'rep/{d:%y%m%d}.csv').read())):
            try: p = (float(r['Lon']), float(r['Lat'])); h = int(r['Time'][:-2] or 0)
            except Exception: continue
            if h != 12: mark(k, p, p)
def table(nm, m, YY):
    y = YY[ids] if len(YY) == len(day) else YY; print(nm); c = CLIM[ids][m]; e0 = ((c - y[m]) ** 2).sum()
    for k, x in enumerate(NM): P, C = z[f'P{k}'][m], z[f'C{k}'][m]; print(f'   {x:44s} accuracy {1 - ((P - y[m]) ** 2).sum() / e0:+.4f} warnings {csi(C, y[m]):.4f}')
for q in (2025, 2026): m = yi == q; table(f'{q} without the {int((late & m).sum())} days Nadocast was late', m & ~late, Y); table(f'{q} on-time days, tornadoes from 13 UTC on ({int(Y2[m & ~late].sum())} of {int(Y[ids][m & ~late].sum())} event points)', m & ~late, Y2)
