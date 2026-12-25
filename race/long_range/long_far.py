# Thunderstorms at 14 and 16 days. Rules: 26. Same steps as long_cat.py. Usage: python3 long_far.py thunder 14|16.  Michael Hugh Harrington. Patent Pending. Measured values only.
import sys, os, glob, numpy as np, pandas as pd, datetime as dtm, warnings, time; warnings.filterwarnings('ignore'); t0 = time.time()
import lightgbm as lgb; from sklearn.linear_model import LogisticRegression; from sklearn.metrics import roc_auc_score; from scipy.ndimage import uniform_filter
TG, K = sys.argv[1], int(sys.argv[2]); LASTY = int(os.environ.get('LASTY', 2024)); c_ = np.column_stack; logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).astype(np.float32); L = lambda v: logit(np.clip(v, .004, .996))
ST = pd.read_csv('../rrfs/stations.csv'); NS = len(ST); TR = np.load('../wx5/truth.npz'); T0 = dtm.date(2005, 1, 1); MO = (5, 6, 7, 8, 9)
def truth(a):
    with np.errstate(invalid='ignore'): return {'heat': lambda: (a['n_pm_t'] >= 5, a['himax'] >= 100), 'humid': lambda: (a['n_pm_t'] >= 5, a['tdmax'] >= 70), 'thunder': lambda: (a['n_pm'] >= 5, a['ts'] > 0)}[TG]()
ok, ev = truth({k: TR[k] for k in ('n_pm_t', 'n_pm', 'himax', 'tdmax', 'ts')}); ev = ev & ok; cal = [T0 + dtm.timedelta(days=k) for k in range(len(ok))]; cm = np.array([d.month for d in cal]); cy = np.array([d.year for d in cal])
num, den = np.zeros((13, NS)), np.zeros((13, NS))
for m in MO: w = (cm == m) & (cy <= 2014); num[m], den[m] = ev[w].sum(0), ok[w].sum(0)
allm = num.sum(1) / np.maximum(den.sum(1), 1); CL = (num + 20 * allm[:, None]) / (den + 20)                     # the climatology of the 1-day races
days = np.nonzero((cy >= 2015) & (cy <= LASTY) & np.isin(cm, MO))[0]; di, si = np.nonzero(ok[days]); y = ev[days][di, si]; yr = cy[days][di]; mon = cm[days][di]; clim = CL[mon, si]; lc = np.log(clim + 1e-4).astype(np.float32); D = [cal[k] for k in days]; doy = np.array([d.timetuple().tm_yday for d in D])[di]
def dew(e): e = np.maximum(e, 1e-2); q = np.log(e / 6.112); return 243.5 * q / (17.67 - q) * 1.8 + 32
def gef(l, shift=0):
    """rain, temperature, dew point, CAPE, moisture, CIN: mean and spread, four sizes, from the run issued l - 1 days before"""
    A = np.full((len(D), NS, 40), np.nan, np.float32)
    for i, d in enumerate(D):
        f = f'{d - dtm.timedelta(days=l - 1):%Y%m%d}.npy'
        if d.year >= 2021 and l <= 16 and os.path.exists('gpmf/' + f): x = np.load('gpmf/' + f)[l - 14]; T, e = x[1] - 273.15, None; e = 6.112 * np.exp(17.67 * T / (T + 243.5)) * np.clip(x[2], 1, 100) / 100; a = [np.log1p(np.maximum(x[0], 0)), T * 1.8 + 32, dew(e), np.sqrt(np.maximum(x[3], 0)), x[4], x[5], np.log1p(np.maximum(x[12], 0)), x[13] * 1.8, np.sqrt(np.maximum(x[15], 0)), x[16]]
        elif False and os.path.exists('gold/' + f): x = np.load('gold/' + f)[(l - 10) // 2]; T = x[1] - 273.15; e = x[2] * 1000 / (0.622 + 0.378 * x[2]); a = [np.log1p(np.maximum(x[0], 0)), T * 1.8 + 32, dew(e), np.sqrt(np.maximum(x[3], 0)), x[4], x[5], np.log1p(np.maximum(x[6], 0)), x[7] * 1.8, np.sqrt(np.maximum(x[9], 0)), x[10]]
        else: continue
        A[i] = np.stack(a).reshape(40, NS).T
    return A[di, si]
def ecm(l):
    jj = np.clip(np.round((ST.lat.values - 24) / .25).astype(int), 0, 104); ii = np.clip(np.round((ST.lon.values + 126) / .25).astype(int), 0, 240); A = np.full((len(D), NS, 90), np.nan, np.float32); nn = np.full((105, 241), np.nan, np.float32)
    for i, d in enumerate(D):
        f = f'enspm/{d:%Y%m%d}_{l}.npz'
        if not os.path.exists(f): continue
        z = np.load(f); F = [*(z['rn'] / 50. if 'rn' in z.files else [nn] * 6), np.log1p(np.maximum(z['rm'], 0)) if 'rm' in z.files else nn, *(z['tn'] / 50. if 'tn' in z.files else [nn] * 6), z['tm'] if 'tm' in z.files else nn, z['ts'] if 'ts' in z.files else nn]
        A[i] = np.concatenate([np.stack([(uniform_filter(np.asarray(v, np.float32), q, mode='nearest') if q > 1 else np.asarray(v, np.float32))[jj, ii] for v in F], 1) for q in (1, 3, 5, 9, 17, 33)], 1)
    return A[di, si]
G, E = gef(K), ecm(K); G1 = gef(K + 1); hr, ht, hG = ~np.isnan(E[:, 0]), ~np.isnan(E[:, 13]), ~np.isnan(G[:, 0]); need = {'heat': ht, 'humid': ht & hr, 'thunder': hr & ht}[TG]; FAR = K > 15; need = hG if FAR else need
def elin(q): b = 15 * q; r = [L(E[:, b + 0]), L(E[:, b + 2]), L(E[:, b + 4]), E[:, b + 6]]; t = [E[:, b + 13], E[:, b + 14], L(E[:, b + 9]), L(E[:, b + 11])]; return c_({'heat': t, 'humid': t + r, 'thunder': r + t}[TG])
def glin(G, q): return c_([G[:, 4 * k + q] for k in range(10)] + [np.maximum(G[:, 4 + q] - 90, 0), np.maximum(G[:, 8 + q] - 65, 0)])
def lr(X, V, T, C=0.5): X = np.nan_to_num(X); mu, sd = X[V].mean(0), X[V].std(0) + 1e-6; return LogisticRegression(C=C, max_iter=2000).fit((X[V] - mu) / sd, y[V]).predict_proba((X[T] - mu) / sd)[:, 1]
FOLD = (di // 7) % 4                         # weeks in turn: the ECMWF summers in the archive are few
GEO = c_([lc, ST.elev.values[si], ST.lat.values[si], ST.lon.values[si], doy]).astype(np.float32); BIO = np.load('biome.npz')['X'][si]; TEST = (2023, 2024) if LASTY == 2024 else (2025,)
PAR = dict(objective='binary', learning_rate=0.03, num_leaves=8, min_data_in_leaf=1500, lambda_l2=50.0, feature_fraction=0.4, bagging_fraction=0.6, bagging_freq=1, max_bin=127, num_threads=2, verbosity=-1, seed=0)
def tree(X, base):
    X = X.astype(np.float32); S = lgb.Dataset(X, label=y.astype(np.float32), params=PAR, free_raw_data=True).construct(); P = {}
    for Y in TEST:
        V = (yr < Y) & base; h = np.full(len(y), np.nan, np.float32)
        for v in range(4):
            r = V & (FOLD == v)
            if r.any(): h[r] = lgb.train(PAR, S.subset(np.nonzero(V & ~r)[0]), 250).predict(X[r])
        T = yr == Y; h[T] = lgb.train(PAR, S.subset(np.nonzero(V)[0]), 250).predict(X[T]); P[Y] = logit(h)
    return P
def csi(a, t): h = (a & t).sum(); return h / max(h + (a & ~t).sum() + (~a & t).sum(), 1)
def cutoff(p, t): c = np.unique(np.quantile(p, np.linspace(.2, .9995, 400))); return c[int(np.argmax([csi(p >= k, t) for k in c]))]
def walk(X, base, Ps=()):
    p, a = np.full(len(y), np.nan), np.zeros(len(y), bool)
    for Y in TEST: V, T = (yr < Y) & base, yr == Y; H = c_([X] + [P[Y][:, None] for P in Ps]); q = lr(H, V, V); p[T] = lr(H, V, T); a[T] = p[T] >= cutoff(q, y[V])
    return p, a
def oof(X, base):
    """a linear forecast for the fitting years without themselves"""
    P = {}
    for Y in TEST:
        V = (yr < Y) & base; h = np.full(len(y), np.nan)
        for v in range(4):
            r = V & (FOLD == v)
            if r.any(): h[r] = lr(X, V & ~r, r)
        T = yr == Y; h[T] = lr(X, V, T); P[Y] = logit(h)
    return P
full = need & hG; T = np.isin(yr, TEST) & full; u, inv = np.unique(di[T], return_inverse=True); rng = np.random.default_rng(0); W = [np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u)) for _ in range(1000)]; e0 = np.bincount(inv, (clim[T] - y[T]) ** 2); bar = 0.0; out = []
print(f'== {TG} {K} days, test {TEST}: {T.sum():,} station-afternoons, {len(u)} afternoons with complete data, {int(y[T].sum()):,} events; learning years ECMWF {sorted(set(yr[need & ~np.isin(yr, TEST)]))}, GEFS {sorted(set(yr[hG & ~np.isin(yr, TEST)]))}  {round(time.time() - t0)} s', flush=True)
KEEP = {}
def show(n, r):
    p, a = r; e = np.bincount(inv, (p[T] - y[T]) ** 2); KEEP[n] = e; acc = 1 - e.sum() / e0.sum(); b = [1 - (e * q).sum() / (e0 * q).sum() for q in W]; by = [round(1 - np.mean((p[T & (yr == Y)] - y[T & (yr == Y)]) ** 2) / np.mean((clim[T & (yr == Y)] - y[T & (yr == Y)]) ** 2), 4) for Y in TEST]
    s = [acc, roc_auc_score(y[T], p[T]), csi(a[T], y[T]), *np.percentile(b, [5, 95])]; out.append([TG, K, n, *s, *by]); print(f'  {n:44s} {acc:+.4f} {s[1]:.4f} {s[2]:.4f} | 90% range {s[3]:+.4f} to {s[4]:+.4f} | {"PASSES" if acc >= bar else "fails "} the bar {bar} | by year {by}  {round(time.time() - t0)} s', flush=True)
show('no weather (place and date)', walk(c_([lc]), full, [tree(GEO, hG)])); FAR or show('ECMWF re-tuned', walk(c_([elin(0), lc]), need)); show('NOAA GEFS re-tuned', walk(c_([glin(G, 0), lc]), hG))
Pe = None if FAR else oof(c_([elin(q) for q in range(6)] + [lc]), need); Pg = oof(c_([glin(G, q) for q in range(4)] + [lc]), hG); P0 = tree(c_([G, GEO, BIO] if FAR else [E, G, G1, GEO, BIO]), hG); show('OURS', walk(lc[:, None], full, [Pg, P0] if FAR else [Pe, Pg, P0]))
os.makedirs('scores_far', exist_ok=True); pd.DataFrame(out).to_csv(f'scores_far/{TG}_{K}_{LASTY}.csv', index=False); print('done')

anyr = np.ones(len(y), bool); NB = c_([GEO, BIO]); N1 = tree(NB, anyr); PAR['seed'] = 1; N2 = tree(NB, anyr); PAR['seed'] = 0; show('no weather, strong (all years, biomes)', walk(c_([lc]), anyr, [N1, N2]))
o = KEEP['OURS']
for n, e in KEEP.items():
    if n != 'OURS':
        d = [((e - o) * q).sum() / (e0 * q).sum() for q in W]; wk = np.unique(di[T])[np.arange(len(u))] // 7; uw = np.unique(wk); rg = np.random.default_rng(1); dw = []
        for _ in range(1000): c = np.bincount(rg.integers(0, len(uw), len(uw)), minlength=len(uw))[np.searchsorted(uw, wk)]; dw.append(((e - o) * c).sum() / (e0 * c).sum())
        print(f'PAIRED ours minus {n}: {(e - o).sum() / e0.sum():+.4f}; by afternoon 90% {np.percentile(d, 5):+.4f} to {np.percentile(d, 95):+.4f}, ahead {100 * np.mean(np.array(d) > 0):.1f}%; by whole week 90% {np.percentile(dw, 5):+.4f} to {np.percentile(dw, 95):+.4f}, ahead {100 * np.mean(np.array(dw) > 0):.1f}%')
