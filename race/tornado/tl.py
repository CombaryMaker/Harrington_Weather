import numpy as np, datetime as dtm, sys
from sklearn.linear_model import LogisticRegression; from sklearn.metrics import roc_auc_score; from scipy.ndimage import gaussian_filter
Z_ = np.load("base.npz"); B = {k: Z_[k] for k in Z_.files}; day = B['days']; jj, ii = B['jj'], B['ii']; n = len(jj); yr = np.array([dtm.date.fromordinal(int(d)).year for d in day]); mo = np.array([dtm.date.fromordinal(int(d)).month for d in day]); doy = np.array([dtm.date.fromordinal(int(d)).timetuple().tm_yday for d in day]); Y = B['y']; NK = list(B['nk'])
logit = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5)))
MASK = np.zeros((81, 138), np.float32); MASK[jj, ii] = 1
def smooth(v, s):
    """v days x points -> smoothed over the points of the country, s in cells of 39 km"""
    o = np.empty_like(v, np.float32); m = gaussian_filter(MASK, s)
    for a in range(len(v)): g = np.zeros((81, 138), np.float32); g[jj, ii] = np.nan_to_num(v[a]); o[a] = (gaussian_filter(g, s) / np.maximum(m, 1e-3))[jj, ii]
    return o
CL = np.zeros((367, n), np.float32)                 # climatology: SPC database 1995-2017, +-15 days, smoothed 120 km
def climatology():
    import csv, os
    if os.path.exists('clim.npy'): return np.load('clim.npy')
    import pyproj; P = pyproj.Proj(proj='lcc', lat_1=38.5, lat_2=38.5, lat_0=38.5, lon_0=-97.5, R=6371229); PX, PY = P(B['lon'], B['lat']); C = np.zeros((366, n), np.float32); seen = set()
    for r in csv.DictReader(open('torn_1950_2025.csv')):
        if not 1995 <= int(r['yr']) <= 2017 or float(r['slat']) == 0: continue
        t = dtm.datetime.fromisoformat(r['date'] + ' ' + r['time']) + dtm.timedelta(hours=-6); x, y = P(float(r['slon']), float(r['slat'])); k = np.nonzero(np.hypot(PX - x, PY - y) <= 40234)[0]; q = min(t.timetuple().tm_yday, 366) - 1; key = [(t.date(), a) for a in k]; new = [a for a in key if a not in seen]; seen.update(new); C[q, [a[1] for a in new]] += 1
    w = np.exp(-.5 * (np.arange(-45, 46) / 15) ** 2); w /= w.sum(); S = np.stack([sum(w[a + 45] * C[(q + a) % 366] for a in range(-45, 46)) for q in range(366)]); S = smooth(S / 23, 3.0) ; S = np.maximum(S, 2e-5); np.save('clim.npy', S); return S
CLIM = climatology()[np.minimum(doy, 366) - 1]
def csi(a, t): h = (a & t).sum(); return h / max(h + (a & ~t).sum() + (~a & t).sum(), 1)
def cutoff(p, t): c = np.unique(np.quantile(p, np.linspace(.9, .9999, 500))); return c[int(np.argmax([csi(p >= k, t) for k in c]))]
def fit(X, y, C=1.0): m, s = X.mean(0), X.std(0) + 1e-6; L = LogisticRegression(C=C, max_iter=2000).fit((X - m) / s, y); return lambda Z: L.predict_proba((Z - m) / s)[:, 1]
