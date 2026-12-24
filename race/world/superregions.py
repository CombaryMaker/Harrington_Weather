# SUPERREGIONS: the stations around a station, eight directions x three distances, adjust its forecast. Idea: Michael Hugh Harrington. Patent Pending. Rules: 15.
# Measured values only.  Usage: python3 superregions.py snow|rain LEAD
import sys, os, json, numpy as np, pandas as pd, datetime as dtm, warnings; warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression; from sklearn.metrics import roc_auc_score
TG, K = sys.argv[1], int(sys.argv[2]); logit = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5)))
f = (f'scores_ingfreeze/snow_1.npz' if TG == 'snow' else 'scores_multi/rain_1.npz') if K == 1 else f'scores_grow25/{TG}_{K}.npz'
z = np.load(f); w = ~np.isnan(z['best']); date, si, y, yr, clim, p0 = (z[k][w] for k in ('date', 'si', 'y', 'yr', 'clim', 'best')); y = y.astype(bool); clim = clim.astype(float); ST = pd.read_csv('../rrfs/stations.csv'); NS = len(ST)
la, lo = np.radians(ST.lat.values), np.radians(ST.lon.values); dl = lo - lo[:, None]
DM = 3959 * 2 * np.arcsin(np.sqrt(np.clip(np.sin((la[:, None] - la) / 2) ** 2 + np.cos(la[:, None]) * np.cos(la) * np.sin(dl / 2) ** 2, 0, 1))); BR = np.degrees(np.arctan2(np.sin(dl) * np.cos(la), np.cos(la[:, None]) * np.sin(la) - np.sin(la[:, None]) * np.cos(la) * np.cos(dl))) % 360
DIR = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW']; RING = [(60, 200), (200, 450), (450, 800)]; sec = (np.round(BR / 45).astype(int)) % 8; MASK = [((DM > a) & (DM <= b) & (sec == d)).astype(np.float32) for a, b in RING for d in range(8)]; NAME = [f'{DIR[d]} {a}-{b}' for a, b in RING for d in range(8)]
d0 = date.min(); ND = date.max() - d0 + 1; di = date - d0; s0 = logit(p0); G = np.full((ND, NS), np.nan, np.float32); E = G.copy(); G[di, si] = s0; E[di, si] = y - p0
def around(A):
    ok = (~np.isnan(A)).astype(np.float32); A0 = np.nan_to_num(A); out = []
    for m in MASK: n = ok @ m.T; out.append(np.where(n > 0, A0 @ m.T / np.maximum(n, 1), np.nan))
    return out
F = np.column_stack([np.nan_to_num(a[di, si] - s0) for a in around(G)]); lag = di - K; good = lag >= 0
M = np.column_stack([np.where(good, np.nan_to_num(a[np.maximum(lag, 0), si]), 0) for a in around(E)] + [np.where(good, np.nan_to_num(E[np.maximum(lag, 0), si]), 0)])          # last evening over before the run
lc = np.log(clim + 1e-4); reg = np.digitize(ST.lat.values[si], [36, 41]) * 3 + np.digitize(ST.lon.values[si], [-105, -88]); B = np.column_stack([s0, lc]); day = np.array([dtm.date.fromordinal(int(d)).day for d in np.unique(date)])[np.unique(date, return_inverse=True)[1]]; half = (day // 4) % 2
def fit(X, V, C): mu, sd = X[V].mean(0), X[V].std(0) + 1e-9; mu[:2], sd[:2] = X[V, :2].mean(0), X[V, :2].std(0) / 30; return LogisticRegression(C=C, max_iter=500).fit((X[V] - mu) / sd, y[V]), mu, sd          # own forecast and climatology practically free, the superregions held low
def use(r, X): return r[0].predict_proba((X - r[1]) / r[2])[:, 1]
def csi(a, t): h = (a & t).sum(); return h / max(h + (a & ~t).sum() + (~a & t).sum(), 1)
def cut(p, t): c = np.unique(np.quantile(p, np.linspace(.5, .9999, 500))); return c[int(np.argmax([csi(p >= k, t) for k in c]))]
def walk(X):
    p, a, ch, W = np.full(len(y), np.nan), np.zeros(len(y), bool), {}, None
    for Y in (2023, 2024, 2025):
        V, T = yr < Y, yr == Y; sc = {}
        for C in (1e-5, 1e-4, 1e-3, 1e-2): sc[C] = sum(np.sum((use(fit(X, V & (half == h), C), X[V & (half != h)]) - y[V & (half != h)]) ** 2) for h in (0, 1))
        C = min(sc, key=sc.get); r = fit(X, V, C); p[T] = use(r, X[T]); q = np.zeros(len(y)); 
        for h in (0, 1): q[V & (half != h)] = use(fit(X, V & (half == h), C), X[V & (half != h)])
        a[T] = p[T] >= cut(q[V], y[V]); ch[Y] = C; W = r[0].coef_[0] / 1.0
    return p, a, ch, W
R = {'finished forecast, no superregions': B, '+ F (forecasts around)': np.column_stack([B, F]), '+ M (misses around)': np.column_stack([B, M]), '+ F + M': np.column_stack([B, F, M])}
FM = np.column_stack([F, M]); R['+ F + M, weights by region'] = np.column_stack([B, FM] + [FM * (reg == g)[:, None] for g in np.unique(reg)]).astype(np.float32); S = {k: walk(X) for k, X in R.items()}; rng = np.random.default_rng(0); bs = lambda p, T: 1 - np.mean((p[T] - y[T]) ** 2) / np.mean((clim[T] - y[T]) ** 2); b = S['finished forecast, no superregions'][0]; out = []
print(f'== {TG}, {K} days: events {int(y[(yr >= 2023) & (yr <= 2024)].sum())} / {int(y[yr == 2025].sum())}; stations in a sector, average', np.round([m.sum(1).mean() for m in MASK], 1).tolist()[:3], '...')
for k, (p, a, ch, W) in S.items():
    l = f'{k:38s}'
    for T in ((yr >= 2023) & (yr <= 2024), yr == 2025):
        u, inv = np.unique(date[T], return_inverse=True); e = np.bincount(inv, (b[T] - y[T]) ** 2 - (p[T] - y[T]) ** 2); r = [bs(p, T), roc_auc_score(y[T], p[T]), csi(a[T], y[T]), 100 * np.mean([(e * np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))).sum() > 0 for _ in range(1000)])]; l += f' {r[0]:.4f} {r[1]:.4f} {r[2]:.4f} ({r[3]:3.0f}%) |'; out.append([TG, K, k, *r])
    print(l, 'shrink', list(ch.values()), flush=True)
W = S['+ F + M'][3]; o = np.argsort(-np.abs(W[2:]))[:8]; nm = ['forecast ' + n for n in NAME] + ['miss ' + n for n in NAME] + ['miss here']; print('own forecast weight', round(float(W[0] * 1), 3), '| strongest superregion weights (same scale: one standard step):', [(nm[i], round(float(W[2 + i]), 3)) for i in o])
os.makedirs('scores_super', exist_ok=True); pd.DataFrame(out).to_csv(f'scores_super/{TG}_{K}.csv', index=False)
