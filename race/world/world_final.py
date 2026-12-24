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
def gb(X, nm):
    def m(V):                                        # rain has many rows: every event and one in three of the other rows, weighted back
        k = np.nonzero(V)[0]; w = np.ones(len(k), np.float32)
        if TG == 'rain': r_ = np.random.default_rng(0).random(len(k)) < 1 / 3; k_ = y[k] | r_; w = np.where(y[k], 1.0, 3.0)[k_]; k = k[k_]
        return HistGradientBoostingClassifier(max_iter=220, learning_rate=0.04, max_leaf_nodes=16, min_samples_leaf=300 if TG == 'snow' else 150, l2_regularization=5.0, random_state=0).fit(X[k], y[k], sample_weight=w)
    p = np.zeros(len(y), np.float32)
    for v in np.unique(yr[tr]): r = yr == v; p[r] = m(tr & ~r).predict_proba(X[r])[:, 1]
    
    for Y in range(2022, 2026):                      # the trees learn from every earlier year, as a live system would
        T = yr == Y
        if T.any(): GB[nm] = m(yr < Y); p[T] = GB[nm].predict_proba(X[T])[:, 1]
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
assert K >= 2; import lightgbm as lgb, gc
la_, lo_ = np.radians(ST.lat.values), np.radians(ST.lon.values); dl_ = lo_ - lo_[:, None]; DM_ = 3959 * 2 * np.arcsin(np.sqrt(np.clip(np.sin((la_[:, None] - la_) / 2) ** 2 + np.cos(la_[:, None]) * np.cos(la_) * np.sin(dl_ / 2) ** 2, 0, 1)))
BR_ = np.degrees(np.arctan2(np.sin(dl_) * np.cos(la_), np.cos(la_[:, None]) * np.sin(la_) - np.sin(la_[:, None]) * np.cos(la_) * np.cos(dl_))) % 360; sec_ = np.round(BR_ / 45).astype(int) % 8
MASK = [((DM_ > a_) & (DM_ <= b_) & (sec_ == d_)).astype(np.float32) for a_, b_ in ((60, 200), (200, 450), (450, 800)) for d_ in range(8)]; dd_ = date - date.min(); SUP = []
for v_ in (own, L(snow), E1[:, 8]):                      # our NOAA-side signal, ECMWF's chance, ECMWF's mean amount: there against here
    G_ = np.full((dd_.max() + 1, NS), np.nan, np.float32); G_[dd_, si] = v_; ok_ = (~np.isnan(G_)).astype(np.float32); G0_ = np.nan_to_num(G_)
    for m_ in MASK: n_ = ok_ @ m_.T; SUP.append(np.where(n_ > 0, G0_ @ m_.T / np.maximum(n_, 1), np.nan)[dd_, si] - v_)
SUP = np.column_stack(SUP).astype(np.float32); PAR = dict(objective='binary', learning_rate=0.04, num_leaves=16, min_data_in_leaf=300, lambda_l2=5.0, max_bin=255, num_threads=2, verbosity=-1, seed=0, deterministic=True, force_col_wise=True)
def gb2(X, nm):
    D_ = lgb.Dataset(X, label=y.astype(np.float32), params=PAR, free_raw_data=True).construct(); q = np.zeros(len(y), np.float32); m = lambda V: lgb.train(PAR, D_.subset(np.nonzero(V)[0]), num_boost_round=220)
    for v in np.unique(yr[tr]): r = yr == v; q[r] = m(tr & ~r).predict(X[r])
    for Y in range(2022, 2026): T = yr == Y; GB[nm] = m(yr < Y); q[T] = GB[nm].predict(X[T])
    print(nm, round(time.time() - t0), 's', flush=True); return logit(q)
HG = {'superregions': gb2(np.column_stack([Xall, SUP]).astype(np.float32, copy=False), 'superregions')}; del SUP; gc.collect(); import json
if K == 2:
    SRC = {'ing': '../multi/in_d2/{:%Y%m%d}.npy', 'multi': '../multi/mu_d2/{:%Y%m%d}.npy'}      # HRRR run of the day before the event day (d2.py), never the event day's own run
    MUL = json.load(open('../multi/names.json')); FD = np.unique(date); assert (np.diff(date) >= 0).all()
    def table(path, keep):
        fn_ = f'/home/claude/multi/tmp_d2{TG}{len(keep)}.dat'; out = np.memmap(fn_, np.float32, 'w+', shape=(len(y), len(keep))); os.unlink(fn_)
        for d_ in FD: r_ = slice(*np.searchsorted(date, [d_, d_ + 1])); f_ = path.format(dtm.date.fromordinal(int(d_))); out[r_] = np.load(f_)[si[r_]][:, keep] if os.path.exists(f_) else np.nan
        return out
    FI = table(SRC['ing'], [c for c in range(252) if c % 3 != 1]); FM = table(SRC['multi'], list(range(344))); print('rows', len(y), 'with the measures', int((~np.isnan(FM[:, 0])).sum()), flush=True); hx_ = ~np.isnan(FM[:, 0])
    q_ = [Xall, FI] + ([FM] if TG == 'rain' else []); X_ = np.memmap(f'/home/claude/multi/tmp_wf{TG}.dat', np.float32, 'w+', shape=(len(y), sum(p.shape[1] for p in q_))); os.unlink(f'/home/claude/multi/tmp_wf{TG}.dat')
    for i_ in range(0, len(y), 50000):
        o_ = 0
        for p in q_: X_[i_:i_ + 50000, o_:o_ + p.shape[1]] = p[i_:i_ + 50000]; o_ += p.shape[1]
    del q_, p, FI, FM; gc.collect(); HG['day2'] = gb2(X_, 'day2'); del X_; gc.collect()
hA = gb(Xall, 'hA'); hE = gb(Xec, 'hE'); f = np.load(f'../wx_long/fin/{TG}_d{K}.npz') if os.path.exists(f'../wx_long/fin/{TG}_d{K}.npz') else None
VAR = {'ECMWF ensemble re-tuned': EX, 'Ours, NOAA start only': c_([cx, LAD]), 'Ours, ECMWF start only': c_([EXS, hE]), 'Ours, both, simple': c_([cx, LAD, EXS]), 'Ours, both, model': c_([cx, hA]), 'Ours, both, all': c_([cx, LAD, EXS, hE, hA]), 'Ours, both, all + new': c_([cx, LAD, EXS, hE, hA, *HG.values()])}
if TG == 'snow': tc = np.nan_to_num(E1[:, 12] - 273.15); VAR['ECMWF ensemble re-tuned'] = c_([EX, tc, np.abs(tc), np.maximum(tc, 0) * L(E1[:, ev])])     # its best shot: with its own temperature
ADD = ['Ours, both, all + new']; OUR = ['Ours, both, simple', 'Ours, both, model', 'Ours, both, all']; OPP = 'ECMWF ensemble re-tuned'
v = yr == 2021; b = yr < 2021
def p21(n): q = np.full(len(y), np.nan); q[v] = fit(np.nan_to_num(VAR[n]), b, v)[1]; return bs(q, v)
P21 = {n: p21(n) for n in OUR}
R = {n: yearly(VAR[n], n) for n in OUR + ADD + [OPP]}; R['ECMWF ensemble as issued'] = (snow, snow >= .5); BP, BA, ch = np.full(len(y), np.nan), np.zeros(len(y), bool), {}
for Y in range(2022, 2026): ch[Y] = ADD[0]; T = yr == Y; BP[T], BA[T] = R[ADD[0]][0][T], R[ADD[0]][1][T]
print(TG, 'day', K, 'version used each year:', ch); R['OURS'] = (BP, BA); out = []; rng = np.random.default_rng(0)
for per, T in (('2022-2024', (yr >= 2022) & (yr <= 2024)), ('2025', yr == 2025)):
    T = T & np.all([~np.isnan(p) for p, _ in R.values()], 0); print(f'== {TG}, {K} days ahead, {per}: {T.sum():,} station-evenings, {int(y[T].sum()):,} events')
    for n, (p, a) in R.items(): r = dict(target=TG, lead=K, period=per, method=n, events=int(y[T].sum()), accuracy=bs(p, T), ranking=roc_auc_score(y[T], p[T]), warnings=csi(a[T], y[T])); out.append(r); print(f"  {n:28s} accuracy {r['accuracy']:+.4f}  ranking {r['ranking']:.4f}  warnings {r['warnings']:.4f}")
    u, inv = np.unique(date[T], return_inverse=True); e = np.bincount(inv, (R[OPP][0][T] - y[T]) ** 2 - (BP[T] - y[T]) ** 2); print(f'  ours ahead of ECMWF re-tuned in {100 * np.mean([(e * np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))).sum() > 0 for _ in range(2000)]):.1f}% of 2,000 redraws')
import joblib; B = ch[2025]; os.makedirs('scores_final', exist_ok=True); os.makedirs('frozen_final', exist_ok=True); pd.DataFrame(out).to_csv(f'scores_final/{TG}_{K}.csv', index=False); np.savez(f'scores_final/{TG}_{K}.npz', date=date, si=si, y=y, yr=yr, clim=clim, best=BP, ec=R[OPP][0])
joblib.dump({'cat': TG, 'lead': K, 'variant': B, 'trees': {k: (v if k in ('hA', 'hE') else v.model_to_string()) for k, v in GB.items()}, 'extra': list(HG), 'last': LAST[(B, 2025)], 'cut': CUT[(B, 2025)]}, f'frozen_final/world_{TG}{K}.joblib', compress=3); w = yr == 2025; joblib.dump(dict(date=date[w], si=si[w], p=BP[w]), f'frozen_final/world_{TG}{K}.check'); print('done', round(time.time() - t0), 's')
