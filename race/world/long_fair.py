# Snow, 6 to 16 days ahead, North America: ours (two starting points) against ECMWF's and NOAA's ensembles, both re-tuned. Rules: 13. Usage: python3 long_snow.py <lead>
# Michael Hugh Harrington. Patent Pending. Measured values only.
import sys, os, json, numpy as np, pandas as pd, datetime as dtm, warnings; warnings.filterwarnings('ignore')
import lightgbm as lgb; from sklearn.linear_model import LogisticRegression; from sklearn.metrics import roc_auc_score
K = int(sys.argv[1]); c_ = np.column_stack; logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).astype(np.float32); L = lambda v: logit(np.clip(v, .004, .996))
ST = pd.read_csv('../rrfs/stations.csv'); NS = len(ST); z = np.load('../wx_long/saved/snow_d5.npz'); w = z['yr'] >= 2020; date, si, y, yr, clim = (z[k][w] for k in ('date', 'si', 'y', 'yr', 'clim')); reg = np.digitize(ST.lat.values[si], [33, 40]) * 4 + np.digitize(ST.lon.values[si], [-110, -97, -85])      # region only; nothing from later forecasts
y = y.astype(bool); lc = np.log(clim + 1e-4); clim = clim.astype(float)
mon = np.array([dtm.date.fromordinal(int(d)).month for d in np.unique(date)])[np.unique(date, return_inverse=True)[1]]; keep = np.isin(mon, (10, 11, 12, 1, 2, 3, 4)); date, si, y, yr, clim, reg, lc, mon = (a[keep] for a in (date, si, y, yr, clim, reg, lc, mon))
UD = np.unique(date); PX = np.searchsorted(UD, date); INV = lambda T: PX[T]
def gefs(l):
    """our columns from the GEFS run issued l - 1 days before the evening: 5 fields x 4 sizes"""
    A = np.full((len(UD), NS, 20), np.nan, np.float32)
    if l <= 16:
        for i, d in enumerate(UD):
            f = f'gefs/{dtm.date.fromordinal(int(d)) - dtm.timedelta(days=l - 1):%Y%m%d}.npy'
            if os.path.exists(f): A[i] = np.load(f)[l - 1].reshape(20, NS).T
    A = A[PX, si]; A[:, [0, 1, 2, 3, 12, 13, 14, 15]] = np.log1p(np.maximum(A[:, [0, 1, 2, 3, 12, 13, 14, 15]], 0)); A[:, 4:8] -= 273.15; return A
G0, G1, G2 = gefs(K), gefs(K + 1), gefs(K + 2); hasG = ~np.isnan(G0[:, 0]); f = f'feat_{K}.npz'; E = None
if os.path.exists(f):
    q = np.load(f); m = {int(d): i for i, d in enumerate(q['date'])}; ix = np.array([m.get(int(d), -1) for d in UD])[PX]; E = np.full((len(y), q['F'].shape[2]), np.nan, np.float32); g = ix >= 0; E[g] = q['F'][ix[g], si[g]]; tm_ = {int(d): 'na_s' in np.load(f'ens/{dtm.date.fromordinal(int(d)):%Y%m%d}_{K}.npz').files for d in UD if os.path.exists(f'ens/{dtm.date.fromordinal(int(d)):%Y%m%d}_{K}.npz')}; hasE = ~np.isnan(E[:, 0]) & np.array([tm_.get(int(d), False) for d in UD])[PX]
def ecx(sz): N = 13 * sz; tc = np.nan_to_num(E[:, N + 12] - 273.15); return c_([L(E[:, N + 11]), L(E[:, N + 2]), L(E[:, N + 1]), E[:, N + 8:N + 11], tc, np.abs(tc), np.maximum(tc, 0) * L(E[:, N + 2])])
def gfx(sz): t = np.nan_to_num(G0[:, 4 + sz]); return c_([G0[:, sz], L(G0[:, 8 + sz]), t, np.abs(t), np.maximum(t, 0) * G0[:, sz], G0[:, 12 + sz], G0[:, 16 + sz]])
def lr(X, V, T): X = np.nan_to_num(X); mu, sd = X[V].mean(0), X[V].std(0) + 1e-6; return LogisticRegression(C=0.5, max_iter=3000).fit((X[V] - mu) / sd, y[V]).predict_proba((X[T] - mu) / sd)[:, 1]
PAR = dict(objective='binary', learning_rate=0.04, num_leaves=8, min_data_in_leaf=600, lambda_l2=20.0, feature_fraction=0.5, bagging_fraction=0.7, bagging_freq=1, num_threads=2, verbosity=-1, seed=0)
tree = lambda X, V: lgb.train(PAR, lgb.Dataset(X[V], label=y[V].astype(np.float32)), 150)
def csi(a, t): h = (a & t).sum(); return h / max(h + (a & ~t).sum() + (~a & t).sum(), 1)
def cutoff(p, t): c = np.unique(np.quantile(p, np.linspace(.5, .9995, 400))); return c[int(np.argmax([csi(p >= k, t) for k in c]))]
use = hasG if E is None else hasG & hasE; XT = c_([G0, G1, G2, G0 - G1, *([E] if E is not None else []), lc, ST.elev.values[si], ST.lat.values[si], ST.lon.values[si], reg, mon]).astype(np.float32)
OX = c_([lc] + [gfx(q) for q in range(4)] + [np.nan_to_num(G1[:, [0, 4, 8]]), np.nan_to_num(G2[:, [0, 4, 8]])] + ([ecx(q) for q in range(4)] if E is not None else []))
R = {}
def walk(X, base, name, tr=False):
    p, a = np.full(len(y), np.nan), np.zeros(len(y), bool)
    for Y in (2022, 2023, 2024) + ((2025,) if E is None else ()):
        V, T = base & (yr < Y), base & (yr == Y); H = X
        if not T.any(): continue
        if tr:                                                 # tree: forecasts for the fitting years are made without that year
            h = np.zeros(len(y), np.float32)
            for v in np.unique(yr[V]): r = V & (yr == v); h[r] = tree(XT, V & ~r).predict(XT[r])
            h[T] = tree(XT, V).predict(XT[T]); H = c_([X, logit(h)])
        q = lr(H, V, V); p[T] = lr(H, V, T); a[T] = p[T] >= cutoff(q, y[V])
    R[name] = (p, a)
if E is not None: walk(c_([ecx(0), lc]), hasE, 'ECMWF re-tuned')
walk(c_([gfx(0), lc]), hasG, 'NOAA GEFS re-tuned'); walk(OX, use, 'OURS', True); ref = [n for n in R if n != 'OURS']; rng = np.random.default_rng(0); out = []
T = np.all([~np.isnan(p) for p, _ in R.values()], 0) & (yr <= 2024); T2 = np.all([~np.isnan(p) for p, _ in R.values()], 0) & (yr == 2025)
for per, T in (('2022-2024', T), ('2025', T2)):
    if y[T].sum() < 20: continue
    print(f'== snow {K} days ahead, {per}: {T.sum():,} station-evenings, {len(np.unique(date[T]))} evenings, {int(y[T].sum()):,} events'); u, inv = np.unique(date[T], return_inverse=True); W = [np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u)) for _ in range(2000)]
    s = lambda p: np.bincount(inv, (p[T] - y[T]) ** 2); e0 = np.bincount(inv, (clim[T] - y[T]) ** 2)
    for n, (p, a) in R.items():
        e = s(p); r = dict(lead=K, period=per, method=n, accuracy=1 - e.sum() / e0.sum(), ranking=roc_auc_score(y[T], p[T]), warnings=csi(a[T], y[T]), skill_sure=100 * np.mean([((e0 - e) * q).sum() > 0 for q in W]), ours_ahead=100 * np.mean([((e - s(R['OURS'][0])) * q).sum() > 0 for q in W])); out.append(r)
        print(f"  {n:20s} accuracy {r['accuracy']:+.4f} ranking {r['ranking']:.4f} warnings {r['warnings']:.4f} | better than climatology in {r['skill_sure']:.1f}% of redraws | ours ahead {r['ours_ahead']:.1f}%", flush=True)
os.makedirs('scores_longfair', exist_ok=True); pd.DataFrame(out).to_csv(f'scores_longfair/snow_{K}.csv', index=False)
