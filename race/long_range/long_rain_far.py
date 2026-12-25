# Heavy rain (evening 00-06 UTC, October to April) at 14 and 16 days. Rules: 27. Usage: python3 long_rain_far.py 14|16 A(2022-2024)|B(2025).  Michael Hugh Harrington. Patent Pending. Measured values only.
import sys, os, numpy as np, pandas as pd, datetime as dtm, warnings, time; warnings.filterwarnings('ignore'); t0 = time.time()
import lightgbm as lgb; from sklearn.linear_model import LogisticRegression; from sklearn.metrics import roc_auc_score; from scipy.ndimage import uniform_filter
K, TEST = int(sys.argv[1]), (2022, 2023, 2024) if sys.argv[2] == 'A' else (2025,); FAR = K > 15; c_ = np.column_stack; logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).astype(np.float32); L = lambda v: logit(np.clip(v, .004, .996))
ST = pd.read_csv('../rrfs/stations.csv'); NS = len(ST); z = np.load('../wx_long/saved/rain_d5.npz'); date, si, y, yr, clim = (z[k] for k in ('date', 'si', 'y', 'yr', 'clim')); m0 = np.array([dtm.date.fromordinal(int(d)).month for d in np.unique(date)])[np.unique(date, return_inverse=True)[1]]
w = (yr >= 2016) & (yr <= max(TEST)) & np.isin(m0, (10, 11, 12, 1, 2, 3, 4)); date, si, y, yr, clim, mon = (a[w] for a in (date, si, y, yr, clim, m0)); y = y.astype(bool); clim = clim.astype(float); lc = np.log(clim + 1e-4).astype(np.float32); UD, PX = np.unique(date, return_inverse=True); cal = [dtm.date.fromordinal(int(d)) for d in UD]
def ecm(l):
    j = np.clip(np.round((ST.lat.values - 24) / .25).astype(int), 0, 104); i = np.clip(np.round((ST.lon.values + 126) / .25).astype(int), 0, 240); A = np.full((len(UD), NS, 30), np.nan, np.float32)
    for q, d in enumerate(cal):
        f = f'ens/{d:%Y%m%d}_{l}.npz'
        if not os.path.exists(f): continue
        e = np.load(f); n = e['na_n'] / float(e['members'] if 'members' in e.files else 50); F = [n[0], n[2], n[5], np.log1p(e['na_m'][0] / 100.0), np.log1p(e['na_m'][1] / 100.0)]
        A[q] = np.concatenate([np.stack([(uniform_filter(np.asarray(v, np.float32), s, mode='nearest') if s > 1 else np.asarray(v, np.float32))[j, i] for v in F], 1) for s in (1, 3, 5, 9, 17, 33)], 1)
    return A[PX, si]
def gefs(l):
    A = np.full((len(UD), NS, 20), np.nan, np.float32)
    for i, d in enumerate(cal):
        f = f'gefs/{d - dtm.timedelta(days=l - 1):%Y%m%d}.npy'
        if l <= 16 and os.path.exists(f): A[i] = np.load(f)[l - 1].reshape(20, NS).T
    A = A[PX, si]; r = [0, 1, 2, 3, 12, 13, 14, 15]; A[:, r] = np.log1p(np.maximum(A[:, r], 0)); A[:, 4:8] -= 273.15; return A
E, G, G1 = ecm(K), gefs(K), gefs(K + 1); hE, hG = ~np.isnan(E[:, 0]), ~np.isnan(G[:, 0]); DOY = np.array([d.timetuple().tm_yday for d in cal])[PX]; DOY = np.where(DOY > 200, DOY - 366, DOY)
GEO = c_([lc, ST.elev.values[si], ST.lat.values[si], ST.lon.values[si], DOY]).astype(np.float32); BIO = np.load('biome.npz')['X'][si]; anyr = np.ones(len(y), bool); FOLD = (PX // 7) % 4
def elin(q): b = 5 * q; return c_([L(E[:, b]), L(E[:, b + 1]), L(E[:, b + 2]), E[:, b + 3], E[:, b + 4]])
def glin(G, q): return c_([G[:, q], L(G[:, 8 + q]), G[:, 4 + q], G[:, 12 + q], G[:, 16 + q]])
def lr(X, V, T, C=0.002): X = np.nan_to_num(X); mu, sd = X[V].mean(0), X[V].std(0) + 1e-6; return LogisticRegression(C=C, max_iter=2000).fit((X[V] - mu) / sd, y[V]).predict_proba((X[T] - mu) / sd)[:, 1]
PAR = dict(objective='binary', learning_rate=0.03, num_leaves=8, min_data_in_leaf=1500, lambda_l2=50.0, feature_fraction=0.4, bagging_fraction=0.6, bagging_freq=1, max_bin=127, num_threads=2, verbosity=-1)
def oof(fit, base):
    """forecast of the test year, and of the fitting years without their own weeks"""
    P = {}
    for Y in TEST:
        V = (yr < Y) & base; h = np.full(len(y), np.nan)
        for v in range(4):
            r = V & (FOLD == v); h[r] = fit(V & ~r, r)
        T = yr == Y; h[T] = fit(V, T); P[Y] = logit(h)
    return P
def tree(X, base, seed=0):
    X = X.astype(np.float32); D = lgb.Dataset(X, label=y.astype(np.float32), params={**PAR, 'seed': seed}, free_raw_data=True).construct()
    return oof(lambda a, b: lgb.train({**PAR, 'seed': seed}, D.subset(np.nonzero(a)[0]), 200).predict(X[b]), base)
lin = lambda X, base: oof(lambda a, b: lr(X, a, b), base)
def csi(a, t): h = (a & t).sum(); return h / max(h + (a & ~t).sum() + (~a & t).sum(), 1)
def cutoff(p, t): c = np.unique(np.quantile(p, np.linspace(.5, .9995, 400))); return c[int(np.argmax([csi(p >= k, t) for k in c]))]
def last(X, base, Ps=()):
    p, a = np.full(len(y), np.nan), np.zeros(len(y), bool)
    for Y in TEST: V, T = (yr < Y) & base, yr == Y; H = c_([X] + [P[Y][:, None] for P in Ps]); q = lr(H, V, V); p[T] = lr(H, V, T); a[T] = p[T] >= cutoff(q, y[V])
    return p, a
full = hG if FAR else hE & hG; T = np.isin(yr, TEST) & full; u, inv = np.unique(date[T], return_inverse=True); wk = u // 7; uw = np.unique(wk); wi = np.searchsorted(uw, wk); rng = np.random.default_rng(1); W = [np.bincount(rng.integers(0, len(uw), len(uw)), minlength=len(uw))[wi] for _ in range(1000)]; e0 = np.bincount(inv, (clim[T] - y[T]) ** 2); KEEP = {}
ly = lambda h: sorted(int(a) for a in set(yr[h & (yr < min(TEST))])); print(f'== heavy rain, Oct-Apr, {K} days, {TEST}: {T.sum():,} station-evenings, {len(u)} evenings, {int(y[T].sum()):,} events; learning years ECMWF {ly(hE)}, GEFS {ly(hG)}  {round(time.time() - t0)} s', flush=True)
def show(n, r):
    p, a = r; e = np.bincount(inv, (p[T] - y[T]) ** 2); KEEP[n] = e; b = [1 - (e * q).sum() / (e0 * q).sum() for q in W]; by = [round(float(1 - np.sum((p[T & (yr == Y)] - y[T & (yr == Y)]) ** 2) / np.sum((clim[T & (yr == Y)] - y[T & (yr == Y)]) ** 2)), 4) for Y in TEST]
    print(f'  {n:42s} {1 - e.sum() / e0.sum():+.4f} {roc_auc_score(y[T], p[T]):.4f} {csi(a[T], y[T]):.4f} | 90% range {np.percentile(b, 5):+.4f} to {np.percentile(b, 95):+.4f} | by year {by}  {round(time.time() - t0)} s', flush=True)
NB = c_([GEO, BIO]); show('place and date, strongest', last(lc[:, None], anyr, [tree(NB, anyr), tree(NB, anyr, 1)]))
FAR or show('ECMWF re-tuned', last(c_([elin(0), lc]), hE)); show('NOAA GEFS re-tuned', last(c_([glin(G, 0), lc]), hG))
Pg = lin(c_([glin(G, q) for q in range(4)] + [lc]), hG)
if FAR: show('OURS', last(lc[:, None], hG, [Pg, tree(c_([G, GEO, BIO]), hG)]))
else: Pe = lin(c_([elin(q) for q in range(6)] + [lc]), hE); P0 = tree(c_([E, G, G1, GEO, BIO]), hE); show('OURS', last(lc[:, None], hE & hG, [Pe, Pg, P0]))
o = KEEP['OURS']
for n, e in KEEP.items():
    if n != 'OURS': d = np.array([((e - o) * q).sum() / (e0 * q).sum() for q in W]); print(f'PAIRED ours minus {n}: {(e - o).sum() / e0.sum():+.4f}; whole weeks 90% {np.percentile(d, 5):+.4f} to {np.percentile(d, 95):+.4f}, ahead {100 * np.mean(d > 0):.1f}%')
print('done')
