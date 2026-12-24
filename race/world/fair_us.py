import re, numpy as np, os, sys, datetime as dtm
s = open('world_score.py').read(); s = s[:s.index("hA = gb(Xall, 'hA')")]; from sklearn.metrics import roc_auc_score
K = int(sys.argv[1]); sys.argv = ['x', 'snow', str(K)]; g = {}; exec(s, g); y, yr, clim, E, date, si = (g[k] for k in ('y', 'yr', 'clim', 'E1', 'date', 'si')); clim = clim.astype(float)
D = np.unique(date); h = {d: (lambda f: os.path.exists(f) and 'na_s' in np.load(f).files)(f'ens/{dtm.date.fromordinal(int(d)):%Y%m%d}_{K}.npz') for d in D}; full = np.array([h[d] for d in date]); tc = np.nan_to_num(E[:, 12] - 273.15)
X = np.nan_to_num(np.column_stack([g['EX'], tc, np.abs(tc), np.maximum(tc, 0) * g['L'](E[:, 2])])); from sklearn.linear_model import LogisticRegression
def lr(V, T): mu, sd = X[V].mean(0), X[V].std(0) + 1e-6; return LogisticRegression(C=0.5, max_iter=3000).fit((X[V] - mu) / sd, y[V]).predict_proba((X[T] - mu) / sd)[:, 1]
z = np.load('scores_ingfreeze/snow_1.npz' if K == 1 else f'scores_grow25/snow_{K}.npz'); m = dict(zip(zip(z['date'].tolist(), z['si'].tolist()), z['best'].tolist())); ours = np.array([m.get(t, np.nan) for t in zip(date.tolist(), si.tolist())])
P = {}
for nm, back in (('two years', 2), ('all years', 9)):
    p = np.full(len(y), np.nan)
    for Y in range(2022, 2026): T = (yr == Y) & full; p[T] = lr((yr < Y) & (yr >= Y - back) & full, T)
    P[nm] = p
csi = g['csi']; ok = full & ~np.isnan(ours) & (yr >= 2022)
def calls(p):
    a = np.zeros(len(y), bool)
    for Y in (2023, 2024, 2025): V = ok & (yr < Y); c = np.unique(np.quantile(p[V], np.linspace(.5, .9999, 500))); th = c[int(np.argmax([csi(p[V] >= k, y[V]) for k in c]))]; a[yr == Y] = p[yr == Y] >= th
    return a
rng = np.random.default_rng(0)
for nm, T, T2 in (('2022-2024', ok & (yr <= 2024), ok & (yr >= 2023) & (yr <= 2024)), ('2025', ok & (yr == 2025), ok & (yr == 2025))):
    f = lambda p, a: (1 - np.mean((p[T] - y[T]) ** 2) / np.mean((clim[T] - y[T]) ** 2), roc_auc_score(y[T], p[T]), csi(a[T2], y[T2])); o = f(ours, calls(ours)); e = [f(p, calls(p)) for p in P.values()]; b = [max(x[q] for x in e) for q in range(3)]; bp = P['two years'] if e[0][0] >= e[1][0] else P['all years']
    u, inv = np.unique(date[T], return_inverse=True); d = np.bincount(inv, (bp[T] - y[T]) ** 2 - (ours[T] - y[T]) ** 2); r = 100 * np.mean([(d * np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))).sum() > 0 for _ in range(1000)])
    print(f'US snow {K} {nm}: ours {o[0]:.4f} {o[1]:.4f} {o[2]:.4f} | ECMWF best of both {b[0]:.4f} {b[1]:.4f} {b[2]:.4f} | {["loses", "wins"][int(o[0] > b[0])]} {["loses", "wins"][int(o[1] > b[1])]} {["loses", "wins"][int(o[2] > b[2])]} | ahead {r:.1f}%', flush=True)
