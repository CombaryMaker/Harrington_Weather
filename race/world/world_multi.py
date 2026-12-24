# North America, 1 to 5 days ahead: ECMWF's ensemble as a rival (as issued and re-tuned) and as a second starting point for ours. Michael Hugh Harrington.
# Patent Pending. Measured values only. Rules: RULES-WORLD-2026-12-23.txt. Usage: python3 world_score.py rain|snow <lead>
# Ours + ECMWF: our four size forecasts and the ladder (NOAA starting point), ECMWF at four sizes (Complexity), ECMWF's earlier run for the same evening (ladder),
# grouped by weather regime (Sets). Learned on evenings up to 2021 (out of fold by year), last step re-tuned yearly on the two years before.
import sys, os, numpy as np, pandas as pd, time, datetime as dtm, warnings; warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
TG, K = sys.argv[1], int(sys.argv[2]); c_ = np.column_stack; t0 = time.time()
def logit(p): p = np.clip(np.asarray(p, np.float32), 1e-6, 1 - 1e-6); return np.log(p / (1 - p)).astype(np.float32)
ST = pd.read_csv('../rrfs/stations.csv'); NS = len(ST); O0 = dtm.date(2015, 1, 1).toordinal(); OD = dtm.date(2025, 12, 31).toordinal() - O0 + 11
def load(k): f = f'../wx_long/saved/{TG}_d{k}.npz' if k >= 4 else f'../reltest/saved/{TG}_day{k}.npz'; return dict(np.load(f)) if os.path.exists(f) else None
z = load(K); date, si, y, yr, clim = z['date'], z['si'], z['y'].astype(bool), z['yr'], z['clim'].astype(np.float32); use = z['ok'].astype(bool) if 'ok' in z else np.ones(len(y), bool)
def ens(k):
    if not os.path.exists(f'feat_{k}.npz'): return None
    q = np.load(f'feat_{k}.npz'); m = np.full(OD, -1); m[q['date'] - O0] = np.arange(len(q['date'])); i = m[date - O0]; F = q['F']; X = np.full((len(date), F.shape[2]), np.nan, np.float32); g = i >= 0; X[g] = F[i[g], si[g]]; return X
E1 = ens(K); have = use & ~np.isnan(E1[:, 0]); w = have & (yr >= 2018); date, si, y, yr, clim, E1 = (a[w] for a in (date, si, y, yr, clim, E1)); E2 = ens(K + 1); lc = np.log(clim + 1e-4); mon = np.array([dtm.date.fromordinal(int(d)).month for d in np.unique(date)])[np.unique(date, return_inverse=True)[1]]
P = [z[f'p{q}'][w] for q in range(4)]; cx = c_([logit(p) for p in P] + [logit(P[q]) - logit(P[q + 1]) for q in range(3)] + [lc]); own = np.mean([logit(p) for p in P], 0)
key = date.astype(np.int64) * 1000 + si
def other(k, shift=0):
    u = load(k)
    if u is None: return own
    a = u['date'].astype(np.int64) * 1000 + u['si']; o = np.argsort(a); i = np.clip(np.searchsorted(a[o], key + shift * 1000), 0, len(a) - 1); g = a[o][i] == key + shift * 1000; v = np.mean([logit(u[f'p{q}']) for q in range(4)], 0)[o][i]; return np.where(g, v, own)
LAD = c_([other(K + 1), other(K + 2)] if K + 1 <= 6 else [own]); reg = np.digitize(ST.lat.values[si], [33, 40]) * 4 + np.digitize(ST.lon.values[si], [-110, -97, -85]); N = 13; ev = 2 if TG == 'snow' else 5
G = [E1] + ([E2] if E2 is not None else []); 
trend = E1[:, 8:11] - E2[:, 8:11] if E2 is not None else np.zeros((len(y), 3), np.float32)
Xall = c_([cx, LAD, *G, trend, ST.elev.values[si], reg, mon]).astype(np.float32); Xec = c_([*G, trend, lc, ST.elev.values[si], reg, mon]).astype(np.float32); tr = yr <= 2021
GB = {}; LAST = {}; CUT = {}
import lightgbm as lgb
PAR = dict(objective='binary', learning_rate=0.04, num_leaves=16, min_data_in_leaf=300, lambda_l2=5.0, max_bin=255, num_threads=2, verbosity=-1, seed=0, deterministic=True, force_col_wise=True, feature_fraction_seed=0)
def gb(X, nm):
    X = X if isinstance(X, np.memmap) else X.astype(np.float32, copy=False); D_ = lgb.Dataset(X, label=y.astype(np.float32), params=PAR, free_raw_data=True).construct(); p = np.zeros(len(y), np.float32)
    def m(V): return lgb.train(PAR, D_.subset(np.nonzero(V)[0]), num_boost_round=220)
    for v in np.unique(yr[tr]): r = yr == v; p[r] = m(tr & ~r).predict(X[r])
    for Y in range(2022, 2026):                      # the trees learn from every earlier year, as a live system would
        T = yr == Y
        if T.any(): GB[nm] = m(yr < Y); p[T] = GB[nm].predict(X[T])
    return logit(p)
def fit(X, V, T, keep=None):
    mu, sd = X[V].mean(0), X[V].std(0) + 1e-6; m = LogisticRegression(C=0.5, max_iter=3000).fit((X[V] - mu) / sd, y[V]); LAST[keep] = (mu, sd, m); f = lambda q: m.predict_proba((X[q] - mu) / sd)[:, 1]; return f(V), f(T)
def csi(a, t): h = (a & t).sum(); return h / max(h + (a & ~t).sum() + (~a & t).sum(), 1)
def yearly(X, nm=None):
    X = np.nan_to_num(X); p, a = np.full(len(y), np.nan), np.zeros(len(y), bool)
    for Y in range(2022, 2026):
        V = (yr < Y) & (yr >= Y - 2); T = yr == Y
        if T.sum() == 0 or y[V].sum() < 20: continue
        q, p[T] = fit(X, V, T, (nm, Y)); c = np.unique(np.quantile(q, np.linspace(0.5, 0.9999, 500))); th = c[int(np.argmax([csi(q >= k, y[V]) for k in c]))]; CUT[(nm, Y)] = float(th); a[T] = p[T] >= th
    return p, a
def bs(p, T): return 1 - np.mean((p[T] - y[T]) ** 2) / np.mean((clim[T] - y[T]) ** 2)
L = lambda v: logit(np.clip(v, 0.004, 0.996)); snow = E1[:, 11] if TG == 'snow' else E1[:, ev]
EX = c_([L(snow), L(E1[:, ev]), L(E1[:, ev - 1]), E1[:, 8:11], lc]); EXS = c_([EX] + [c_([L(E1[:, N * q + (11 if TG == 'snow' else ev)]), E1[:, N * q + 8:N * q + 11]]) for q in (1, 2, 3)])
import json, sys, gc
MUL, MO = json.load(open('../multi/names.json')), json.load(open('../ingr/names.json')); FD = np.unique(date); PX = np.searchsorted(FD, date)
def table(path, nc, keep):
    fn_ = f'/home/claude/multi/tmp_{TG}{K}_{len(keep)}.dat'; out = np.memmap(fn_, np.float32, 'w+', shape=(len(y), len(keep))); os.unlink(fn_)   # kept on disk: the machine has 8 GB
    for i_ in range(0, len(y), 50000): out[i_:i_ + 50000] = np.nan
    for i_, d_ in enumerate(FD):
        f_ = path.format(dtm.date.fromordinal(int(d_)))
        if os.path.exists(f_): r_ = np.nonzero(PX == i_)[0] if False else slice(*np.searchsorted(date, [d_, d_ + 1])); out[r_] = np.load(f_)[si[r_]][:, keep]
    return out
assert (np.diff(date) >= 0).all()
gI = np.array([x[0] for x in MO] * 2); kI = [c for c in range(len(gI)) if c % 3 != 1]; FI = table('../ingr/in/{:%Y%m%d}.npy', len(gI), kI)
gM = np.array([x[0] for x in MUL]); FMU = table('../multi/mu/{:%Y%m%d}.npy', len(gM), list(range(len(gM)))); print('rows with multi', int((~np.isnan(FMU[:, 0])).sum()), 'of', len(y), flush=True)
HG = {}; WANT = sys.argv[3].split(',')                                       # A,B,C,D,ABCD,-A,-B,-C,-D,ing,every
def cols(w):
    if w == 'ing': return [Xall, FI]
    if w == 'every': return [Xall, FI, FMU]
    k = np.isin(gM, list('ABCD' if w == 'ABCD' else w)) if w[0] != '-' else ~np.isin(gM, list(w[1:])); return [Xall, FMU[:, k]]
for g_ in WANT:
    q_ = cols(g_); X_ = np.memmap('/home/claude/multi/tmp_x.dat', np.float32, 'w+', shape=(len(y), sum(a.shape[1] for a in q_))); os.unlink('/home/claude/multi/tmp_x.dat')
    for i_ in range(0, len(y), 50000):
        o_ = 0
        for a in q_: X_[i_:i_ + 50000, o_:o_ + a.shape[1]] = a[i_:i_ + 50000]; o_ += a.shape[1]
    del q_, a
    if g_ == WANT[-1]: FI = FMU = None                # last group: the source tables are no longer needed
    gc.collect(); HG[g_] = gb(X_, g_); del X_; gc.collect(); print(g_, round(time.time() - t0), 's', flush=True)
hA = gb(Xall, 'hA'); hE = gb(Xec, 'hE'); f = np.load(f'../wx_long/fin/{TG}_d{K}.npz') if os.path.exists(f'../wx_long/fin/{TG}_d{K}.npz') else None
VAR = {'ECMWF ensemble re-tuned': EX, 'Ours, NOAA start only': c_([cx, LAD]), 'Ours, ECMWF start only': c_([EXS, hE]), 'Ours, both, simple': c_([cx, LAD, EXS]), 'Ours, both, model': c_([cx, hA]), 'Ours, both, all': c_([cx, LAD, EXS, hE, hA]), **{f'Ours, both, all + {g_}': c_([cx, LAD, EXS, hE, hA, HG[g_]]) for g_ in HG}}
# choice on 2021, last step fitted on the learn years before it
v = yr == 2021; b = yr < 2021
if y[b].sum() > 50: pick = {n: float(1 - np.mean((fit(np.nan_to_num(X), b, v)[1] - y[v]) ** 2) / np.mean((clim[v] - y[v]) ** 2)) for n, X in VAR.items()}; print(TG, 'day', K, 'on 2021:', {n: round(q, 4) for n, q in pick.items()}); best = max((n for n in pick if n.startswith('Ours, both')), key=pick.get)
else: best = 'Ours, both, all'
R = {'ECMWF ensemble as issued': (snow, snow >= .5), **{n: yearly(X, n) for n, X in VAR.items()}}; out = []
if f is not None:
    a = f['date'].astype(np.int64) * 1000 + f['si']; a = a + (O0 * 1000 if f['date'].max() < 100000 else 0); o = np.argsort(a); i = np.clip(np.searchsorted(a[o], key), 0, len(a) - 1); g = a[o][i] == key; R['Ours as now (NOAA start, full ladder)'] = (np.where(g, f['best'][o][i], np.nan), None)
rng = np.random.default_rng(0)
for per, T in (('2022-2024', (yr >= 2022) & (yr <= 2024)), ('2025', yr == 2025)):
    T = T & np.all([~np.isnan(p) for p, _ in R.values()], 0)
    if y[T].sum() < 20: continue
    print(f'\n== {TG}, {K} days ahead, {per}: {T.sum():,} station-evenings, {len(np.unique(date[T]))} evenings, {int(y[T].sum()):,} events   (chosen on 2021: {best})')
    for n, (p, a) in R.items(): r = dict(target=TG, lead=K, period=per, method=n, rows=int(T.sum()), events=int(y[T].sum()), accuracy=round(bs(p, T), 4), ranking=round(roc_auc_score(y[T], p[T]), 4), warnings=None if a is None else round(csi(a[T], y[T]), 4), chosen=best); out.append(r); print(f"  {n:38s} accuracy {r['accuracy']:+.4f}  ranking {r['ranking']:.4f}  warnings {r['warnings']}")
    u, inv = np.unique(date[T], return_inverse=True); e = {n: np.bincount(inv, (R[n][0][T] - y[T]) ** 2) for n in (best, 'ECMWF ensemble re-tuned', 'ECMWF ensemble as issued')}; W = [np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u)) for _ in range(2000)]
    for n in list(e)[1:]: print(f'  {best} ahead of {n} in {100 * np.mean([((e[n] - e[best]) * q).sum() > 0 for q in W]):.1f}% of 2,000 redraws')
os.makedirs('scores_multi', exist_ok=True); pd.DataFrame(out).to_csv(f'scores_multi/{TG}_{K}.csv', index=False); np.savez(f'scores_multi/{TG}_{K}.npz', date=date, si=si, y=y, yr=yr, clim=clim, best=R[best][0], ec=R['ECMWF ensemble re-tuned'][0]); import joblib
os.makedirs('frozen_multi', exist_ok=True); w = yr == 2025; joblib.dump({'cat': TG, 'lead': K, 'variant': best, 'trees': {k: v for k, v in GB.items()}, 'last': LAST[(best, 2025)], 'cut': CUT[(best, 2025)]}, f'frozen_multi/world_{TG}{K}.joblib', compress=3)
joblib.dump(dict(date=date[w], si=si[w], p=R[best][0][w]), f'frozen_multi/world_{TG}{K}.check'); print('done', round(time.time() - t0), 's')
