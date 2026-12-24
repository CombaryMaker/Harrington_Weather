# Fog, hail and severe wind, 2025, against NOAA's National Blend. Rules: RULES-NATIONAL-BLEND-2026-12-24.txt (part of 14:50). Michael Hugh Harrington. Patent Pending. Measured values only.
import sys, os, glob, re, numpy as np, pandas as pd, joblib, datetime as dtm, warnings; warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression; from sklearn.metrics import roc_auc_score
R = '/home/claude/harrington_weather/models/'; c_ = np.column_stack; D0 = dtm.date(2021, 1, 1); ND = 1826; DAY = [D0 + dtm.timedelta(k) for k in range(ND)]; YR = np.array([d.year for d in DAY]); MO = np.array([d.month for d in DAY]); IX = {f'{d}': i for i, d in enumerate(DAY)}; out = []
def csi(a, t): h = (a & t).sum(); return h / max(h + (a & ~t).sum() + (~a & t).sum(), 1)
def cutoff(p, t): c = np.unique(np.quantile(p, np.linspace(.2, .9999, 800))); return c[int(np.argmax([csi(p >= k, t) for k in c]))]
def race(nm, y, yr, clim, p, X, ok, call, ncall, day, issued=''):
    """Blend re-tuned on 2021-2024; ours as frozen; ncall: how many yes calls ours made in 2025 in its own race (its own cut-off, chosen on 2017-2018)"""
    X = np.nan_to_num(X.astype(float)); V, T = ok & (yr < 2025), ok & (yr == 2025) & ~np.isnan(p); m, s = X[V].mean(0), X[V].std(0) + 1e-6; L = LogisticRegression(C=.5, max_iter=3000).fit((X[V] - m) / s, y[V]); q = L.predict_proba((X - m) / s)[:, 1]; cb = cutoff(q[V], y[V])
    full = p[(yr == 2025) & ~np.isnan(p)]; co = np.sort(full)[::-1][ncall - 1]; b = lambda v: 1 - np.mean((v[T] - y[T]) ** 2) / np.mean((clim[T] - y[T]) ** 2); o = [b(p), roc_auc_score(y[T], p[T]), csi(p[T] >= co, y[T])]; r = [b(q), roc_auc_score(y[T], q[T]), csi(q[T] >= cb, y[T])]; i = csi(call[T], y[T]) if call is not None else np.nan
    e = [r[0], r[1], np.nanmax([r[2], i])]; u, inv = np.unique(day[T], return_inverse=True); g = np.bincount(inv, (q[T] - y[T]) ** 2 - (p[T] - y[T]) ** 2); rng = np.random.default_rng(0); pr = 100 * np.mean([(g * np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))).sum() > 0 for _ in range(1000)])
    out.append([nm, len(u), int(y[T].sum()), *o, *e, i, pr]); print(f'{nm:26s} 2025 {len(u)} days {int(y[T].sum())} events of {T.sum()} | ours {o[0]:.4f} {o[1]:.4f} {o[2]:.4f} | Blend best {e[0]:.4f} {e[1]:.4f} {e[2]:.4f} | ' + ' '.join('win ' if o[j] > e[j] else 'LOSS' for j in range(3)) + f' | ahead {pr:.0f}% of redraws | Blend as issued, warnings {i:.4f} {issued}', flush=True)
def calls(c, tag):
    """yes calls of our 2025 forecast in its own race, from the freeze log"""
    for l in open(R + f'{c}_freeze_log.txt'):
        if tag in l: n = re.findall(r'[\d.]+', l.split(':')[-1] if ':' in l else l); return int(float(n[-3])) + int(float(n[-2]))
    raise SystemExit('no line ' + tag)
if len(sys.argv) < 2 or sys.argv[1] == 'fog':
    M = joblib.load(R + 'fog.joblib'); ST = pd.read_csv('stations.csv'); sx = {s: i for i, s in enumerate(ST.sid)}; VS = np.full((ND, 384), np.nan, np.float32); P = VS.copy(); C = M['check']
    for f in sorted(glob.glob('fogt/asos/*.csv')):
        A = pd.read_csv(f, usecols=['station', 'valid', 'vsby']).dropna(); t = pd.to_datetime(A.valid); h = t.dt.hour; k = (h >= 6) & (h <= 11) | ((h == 12) & (t.dt.minute == 0)); A = A[k]; A['n'] = ((t[k] - pd.Timestamp(D0)).dt.days - 1).values; g = A.groupby(['station', 'n']).vsby.agg(['min', 'count']).reset_index(); g = g[(g['count'] >= 4) & (g.n >= 0) & (g.n < ND) & g.station.isin(sx)]
        VS[g.n.values, [sx[s] for s in g.station]] = g['min'].values
    P[[IX[d] for d in C['day']], C['sid']] = C['p']; di, si = np.nonzero(~np.isnan(VS)); Z = np.load('nbs.npz'); F = [str(x) for x in Z['fields']]; X = Z['ev'][di, si]; g = lambda n, q: X[:, q, F.index(n)]; vis = np.stack([g('vis', q) for q in (2, 3, 4)]); ok = ~np.isnan(vis).any(0); v = np.nanmin(vis, 0); cg = np.nanmin(np.where(np.stack([g('cig', q) for q in (2, 3, 4)]) < 0, 250, np.stack([g('cig', q) for q in (2, 3, 4)])), 0); dd = np.nanmin(np.stack([g('tmp', q) - g('dpt', q) for q in (2, 3, 4)]), 0); ws = np.nanmin(np.stack([g('wsp', q) for q in (2, 3, 4)]), 0)
    cl = M['CLIM'][MO[di], si]; race('Dense fog', VS[di, si] < .5, YR[di], cl, P[di, si], c_([np.log(np.maximum(v, .5)), v <= 5, v <= 10, v <= 30, vis.T, np.log(np.maximum(cg, 1)), dd, np.minimum(dd, 3), ws, g('p06', 4), np.log(cl + 1e-4)]), ok, v < 5, calls('fog', os.environ.get('FOGTAG', 'FINAL 2025: Ours, multi-size')) if 'FOGN' not in os.environ else int(os.environ['FOGN']), di)
else:
    for t, tag, col, line in (('hail', '1in', 'Size', 'AREA 1in FINAL 2025: Ours real-time, multi-size'), ('wind', 'any', 'Speed', 'AREA any FINAL 2025: Ours real-time, multi-size')):
        M = joblib.load(R + t + '.joblib'); Y = np.zeros((ND, 15, 27), bool); have = np.ones(ND, bool)
        def put(i, a, b):
            a, b = int(round((55.0 - a) / 2.5)), int(round((b % 360 - 235.0) / 2.5))
            if 0 <= a < 15 and 0 <= b < 27: Y[i, a, b] = True
        H = pd.read_csv(f'spc/1955-2024_{t}.csv', low_memory=False); H = H[(H.yr >= 2020) & (H.slat > 0)]; H = H[H.mag >= 1.0] if t == 'hail' else H
        for c, a, b in zip((pd.to_datetime(H.date + ' ' + H.time) - pd.Timedelta(hours=6)).dt.strftime('%Y-%m-%d'), H.slat, H.slon):
            if c in IX: put(IX[c], a, b)
        for i in np.nonzero(YR == 2025)[0]:
            f = f'spc/{t}/{DAY[i]:%Y%m%d}.csv'
            if not os.path.exists(f): have[i] = False; continue
            try: q = pd.read_csv(f)
            except Exception: continue
            s = pd.to_numeric(q.get(col), errors='coerce'); la, lo = pd.to_numeric(q.get('Lat'), errors='coerce'), pd.to_numeric(q.get('Lon'), errors='coerce'); k = np.isfinite(la) & np.isfinite(lo) & ((s >= 100) if t == 'hail' else True)
            for a, b in zip(la[k], lo[k]): put(i, a, b)
        B = np.full((ND, 18, 15, 27), np.nan, np.float32)
        for i, d in enumerate(DAY):
            f = f'bg/{d:%Y%m%d}.npz'
            if os.path.exists(f): z = np.load(f); B[i] = np.concatenate([z['mx'], z['mean']])
        di, yy, xx = np.nonzero(np.broadcast_to(M['M'], (ND, 15, 27))); P = np.full((ND, 405), np.nan); C = M['check']; P[[IX[d] for d in C['day']], C['cell']] = C['p'][tag]; X = B[di, :, yy, xx]; ok = have[di] & ~np.isnan(X[:, 1]) & ~np.isnan(X[:, 5]) & ~np.isnan(X[:, 8]); cl = M['cl1'][MO[di], yy, xx]
        ts, gu, ca = np.nan_to_num(X[:, [0, 1, 2, 3]]), np.nan_to_num(X[:, [4, 5, 6]]), np.sqrt(np.maximum(np.nan_to_num(X[:, [7, 8]]), 0)); tm = np.nan_to_num(X[:, 9:13]); mx = ts.max(1)
        race({'hail': 'Hail, 1 inch or more', 'wind': 'Severe wind'}[t], Y[di, yy, xx], YR[di], cl, P[di, yy * 27 + xx], c_([ts, tm, mx, np.log1p(mx), gu, gu.max(1), np.maximum(gu.max(1) - 15, 0), np.nan_to_num(X[:, 13:16]), ca, np.sqrt(np.maximum(np.nan_to_num(X[:, 16:18]), 0)), mx * ca.max(1) / 1000, mx * gu.max(1) / 100, np.log(cl + 1e-4)]), ok, None, calls(t, line), di, '(the Blend issues no such forecast; built from its thunder chance, gusts and CAPE)')
pd.DataFrame(out).to_csv(f"blend_2025_{sys.argv[1] if len(sys.argv) > 1 else 'fog'}.csv", index=False)
