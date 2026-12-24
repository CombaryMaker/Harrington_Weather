# Dense fog (2025) and thunderstorms (2022-2025) against NOAA's LAMP. Rules: part of 15:50. Michael Hugh Harrington. Patent Pending. Measured values only.
import glob, sys, re, numpy as np, pandas as pd, joblib, datetime as dtm, warnings; warnings.filterwarnings('ignore'); from sklearn.linear_model import LogisticRegression; from sklearn.metrics import roc_auc_score
c_ = np.column_stack; D0 = pd.Timestamp('2021-01-01'); ND = 1826; DAY = [dtm.date(2021, 1, 1) + dtm.timedelta(k) for k in range(ND)]; YR = np.array([d.year for d in DAY]); MO = np.array([d.month for d in DAY]); IX = {str(d): i for i, d in enumerate(DAY)}; ST = pd.read_csv('stations.csv'); sx = {s: i for i, s in enumerate(ST.sid)}
F = 'vis cig cvs ccg tmp dpt wsp cld lp1 cp1 p01 ppo'.split(); A = {'fog': np.full((ND, 384, 7, len(F)), np.nan, np.float32), 'th': np.full((ND, 384, 7, len(F)), np.nan, np.float32)}; V = {'fog': (18, 30), 'th': (12, 18)}; CLD = {'CL': 0, 'FW': 1, 'SC': 2, 'BK': 3, 'OV': 4}
for f in sorted(glob.glob('lav/*.csv.gz')):
    s = sx[f.split('/')[1][1:].split('_')[0]]; d = pd.read_csv(f, low_memory=False)
    if len(d) == 0: continue
    d['cld'] = d.cld.astype(str).str.strip().map(CLD); r, t = pd.to_datetime(d.runtime), pd.to_datetime(d.ftime); X = d[F].apply(pd.to_numeric, errors='coerce').values.astype(np.float32); day = (r.dt.normalize() - D0).dt.days.values; rh = r.dt.hour.values; h = ((t - D0).dt.total_seconds() // 3600).values.astype(int) - 24 * day
    for k, (run, a) in V.items(): m = (rh == run) & (h >= a) & (h <= a + 6) & (day >= 0) & (day < ND); A[k][day[m], s, h[m] - a] = X[m]
csi = lambda a, t: (a & t).sum() / max((a | t).sum(), 1)
def cutoff(p, t): c = np.unique(np.quantile(p, np.linspace(.2, .9999, 800))); return c[int(np.argmax([csi(p >= k, t) for k in c]))]
def show(nm, y, yr, clim, day, p, X, ok, call, raw, oc, tests):
    X = np.nan_to_num(X.astype(float))
    for per, Ys in tests:
        q, a, o = np.full(len(y), np.nan), np.zeros(len(y), bool), np.zeros(len(y), bool)
        for Y in Ys:
            V, T = ok & (yr < Y), ok & (yr == Y); m, s = X[V].mean(0), X[V].std(0) + 1e-6; L = LogisticRegression(C=.5, max_iter=3000).fit((X[V] - m) / s, y[V]); q[T] = L.predict_proba((X[T] - m) / s)[:, 1]; a[T] = q[T] >= cutoff(L.predict_proba((X[V] - m) / s)[:, 1], y[V]); o[T] = p[T] >= (oc if oc else cutoff(p[V & ~np.isnan(p)], y[V & ~np.isnan(p)]))
        T = ok & np.isin(yr, Ys) & ~np.isnan(p); b = lambda v: 1 - np.mean((v[T] - y[T]) ** 2) / np.mean((clim[T] - y[T]) ** 2); O = [b(p), roc_auc_score(y[T], p[T]), csi(o[T], y[T])]; R = [b(q), roc_auc_score(y[T], q[T]), csi(a[T], y[T])]; I = [b(raw), roc_auc_score(y[T], raw[T]), csi(call[T], y[T])] if raw is not None else [np.nan, np.nan, csi(call[T], y[T])]; E = [np.nanmax([R[j], I[j]]) for j in range(3)]
        u, inv = np.unique(day[T], return_inverse=True); g = np.bincount(inv, (q[T] - y[T]) ** 2 - (p[T] - y[T]) ** 2); rng = np.random.default_rng(0); pr = 100 * np.mean([(g * np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))).sum() > 0 for _ in range(1000)])
        print(f'{nm} {per}: {len(u)} days {int(y[T].sum())} events | ours {O[0]:.4f} {O[1]:.4f} {O[2]:.4f} | LAMP best {E[0]:.4f} {E[1]:.4f} {E[2]:.4f} | ' + ' '.join('win ' if O[j] > E[j] else 'LOSS' for j in range(3)) + f' | ahead {pr:.0f}% | as issued {np.round(I, 4)}', flush=True)
M = joblib.load('/home/claude/harrington_weather/models/fog.joblib'); VS = np.full((ND, 384), np.nan, np.float32); P = VS.copy(); C = M['check']; P[[IX[d] for d in C['day']], C['sid']] = C['p']
for f in sorted(glob.glob('fogt/asos/*.csv')):
    Q = pd.read_csv(f, usecols=['station', 'valid', 'vsby']).dropna(); t = pd.to_datetime(Q.valid); h = t.dt.hour; k = (h >= 6) & (h <= 11) | ((h == 12) & (t.dt.minute == 0)); Q = Q[k]; Q['n'] = ((t[k] - D0).dt.days - 1).values; g = Q.groupby(['station', 'n']).vsby.agg(['min', 'count']).reset_index(); g = g[(g['count'] >= 4) & (g.n >= 0) & (g.n < ND) & g.station.isin(sx)]; VS[g.n.values, [sx[s] for s in g.station]] = g['min'].values
di, si = np.nonzero(~np.isnan(VS)); X = A['fog'][di, si]; G = lambda n: X[:, :, F.index(n)]; ok = np.isfinite(G('vis')).sum(1) >= 5; y = VS[di, si] < .5; cl = M['CLIM'][MO[di], si]; v, cv = G('vis'), G('cvs'); mv, mc = np.nanmin(v, 1), np.nanmin(cv, 1); full = np.sort(C['p'])[::-1][2085 + 3216 - 1]
show('Dense fog', y, YR[di], cl, di, P[di, si], c_([mv, mc, np.nanmean(v, 1), np.nanmean(cv, 1), *[mv <= k for k in range(1, 7)], *[mc <= k for k in range(1, 7)], (v <= 1).sum(1), (cv <= 1).sum(1), (v <= 2).sum(1), (cv <= 2).sum(1), np.nanmin(G('cig'), 1), np.nanmin(G('ccg'), 1), np.nanmin(G('tmp') - G('dpt'), 1), np.nanmin(G('wsp'), 1), np.nanmean(G('cld'), 1), np.log(cl + 1e-4)]), ok, mv <= 1, None, full, [('2025', (2025,))])
sys.path.insert(0, '.'); src = open('score_new.py').read(); ns = {}; exec(src[:src.index("R = [('Heavy rain', 1")], ns); date, s2, y, yr, clim, p = ns['station']('thunder', '../wx5/improve1_thunder.npz', 'pm'); d2 = date - D0.date().toordinal(); X = A['th'][d2, s2]; l, c, r, w = (np.nan_to_num(X[:, :, F.index(n)]) for n in ('lp1', 'cp1', 'p01', 'ppo')); ok = np.isfinite(X[:, :, F.index('lp1')]).sum(1) >= 5
any_ = lambda q: 100 * (1 - np.prod(1 - np.clip(q, 0, 99) / 100, 1)); lg = lambda q: np.log((q + 1) / (101 - q))
show('Thunderstorms', y, yr, clim, d2, p, c_([l.max(1), c.max(1), lg(l.max(1)), lg(c.max(1)), l.mean(1), c.mean(1), any_(l), lg(any_(l)), any_(c), l[:, 1:], c[:, 1:], r.max(1), w.max(1), np.log(clim + 1e-4)]), ok, l.max(1) >= 50, l.max(1) / 100, None, [('2022-2024', (2022, 2023, 2024)), ('2025', (2025,))])
