# Europe, evening 18-24 UTC, 1 to 5 days ahead: ECMWF's ensemble as issued and re-tuned against our steps on the same ensemble (European start only; no other input).
# Sets (country group, season), Complexity (four sizes), ladder (ECMWF's run of the day before for the same evening, and our own forecast of that run at the stations around),
# station record. Learned on 2020-2021, last step re-tuned yearly on the two years before. Rules: RULES-WORLD. Michael Hugh Harrington. Patent Pending. Measured values only.
# Usage: python3 eu_score.py rain|snow <lead>
import sys, os, numpy as np, pandas as pd, time, datetime as dtm, warnings; warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
TG, K = sys.argv[1], int(sys.argv[2]); c_ = np.column_stack; t0 = time.time()
def logit(p): p = np.clip(np.asarray(p, np.float32), 1e-6, 1 - 1e-6); return np.log(p / (1 - p)).astype(np.float32)
ST = pd.read_csv('eu_stations.csv'); NS = len(ST); T0 = dtm.date(2005, 1, 1).toordinal(); z = np.load('eu_truth.npz'); RS, SN = z['RS'], z['SN']; OK = ~np.isnan(RS); EV = OK & ((RS >= 12.7) if TG == 'rain' else ((RS >= 2.54) & SN))
MO = range(1, 13) if TG == 'rain' else (10, 11, 12, 1, 2, 3, 4); mday = np.array([dtm.date.fromordinal(T0 + k).month for k in range(len(RS))]); yday = np.array([dtm.date.fromordinal(T0 + k).year for k in range(len(RS))]); cl = yday <= 2014
num = np.array([(EV[cl & (mday == m)]).sum(0) for m in range(1, 13)], float); den = np.array([(OK[cl & (mday == m)]).sum(0) for m in range(1, 13)], float); mm = np.isin(np.arange(1, 13), list(MO)); num[~mm] = 0; den[~mm] = 0
# climatology 2005-2014: station and month, leaning on the station's own year and on the network's month
net = num.sum(1) / np.maximum(den.sum(1), 1); st_ = (num.sum(0) + 200 * num.sum() / den.sum()) / (den.sum(0) + 200); CL = (num + 60 * net[:, None] * (st_ / (num.sum() / den.sum()))[None]) / (den + 60)
def feat(k):
    if not os.path.exists(f'eufeat_{k}.npz'): return None
    q = np.load(f'eufeat_{k}.npz'); return dict(zip(q['date'].tolist(), range(len(q['date'])))), q['F']
f1, f2 = feat(K), feat(K + 1); days = [d for d in sorted(f1[0]) if dtm.date.fromordinal(d).month in MO and d - T0 < len(RS)]; D = np.array(days); di, si = np.nonzero(OK[D - T0]); date = D[di]; y = EV[date - T0, si]; mon = mday[date - T0]; yr = yday[date - T0]; clim = CL[mon - 1, si].astype(np.float32); lc = np.log(clim + 1e-5)
E1 = f1[1][[f1[0][d] for d in days]][di, si]; E2 = np.full_like(E1, np.nan)
if f2: h = np.array([f2[0].get(d, -1) for d in days])[di]; g = h >= 0; E2[g] = f2[1][h[g], si[g]]
trend = E1[:, 8:11] - E2[:, 8:11]; reg = np.digitize(ST.lat.values[si], [43, 48, 54, 60]) * 4 + np.digitize(ST.lon.values[si], [0, 10, 22]); sea = np.digitize(mon, [3, 6, 9, 12]) % 4; hx = lambda a: a.astype(np.float32)
la, lo = np.radians(ST.lat.values), np.radians(ST.lon.values); dm = 3959 * 2 * np.arcsin(np.sqrt(np.clip(np.sin((la[:, None] - la) / 2) ** 2 + np.cos(la[:, None]) * np.cos(la) * np.sin((lo[:, None] - lo) / 2) ** 2, 0, 1)))
# station memory: how the ensemble mean rain has compared with the reports at this station, fading, only days over before the run (run day = D - (K-1))
R = np.log1p(np.where(OK, RS, np.nan)); G = np.full(RS.shape, np.nan, np.float32); G[date - T0, si] = E1[:, 8]; er = R - G; MEM = []
for tau in (30.0, 180.0):
    a = np.exp(-1 / tau); n = d_ = np.zeros(NS); B = np.zeros(RS.shape, np.float32)
    for t in range(len(RS)): B[t] = n / (d_ + 5.0); n = n * a + np.nan_to_num(er[t]); d_ = d_ * a + ~np.isnan(er[t])
    MEM.append(B[np.maximum(date - T0 - (K - 1), 0), si])
MEM = c_(MEM); tr = yr <= 2021; N = 13; ev = 2 if TG == 'snow' else 5; w = 11 if TG == 'snow' else ev; L = lambda v: logit(np.clip(v, 0.004, 0.996))
def gb(X):
    m = lambda V: HistGradientBoostingClassifier(max_iter=220, learning_rate=0.04, max_leaf_nodes=16, min_samples_leaf=300, l2_regularization=5.0, random_state=0).fit(X[V], y[V]); p = np.zeros(len(y), np.float32); half = np.array([dtm.date.fromordinal(int(d)).month for d in D])[di]
    for v in np.unique(yr[tr]): r = yr == v; p[r] = m(tr & ~r).predict_proba(X[r])[:, 1]
    for Y in range(2022, 2026):
        r = yr == Y
        if r.any(): p[r] = m(yr < Y).predict_proba(X[r])[:, 1]
    return logit(p)
XA = hx(c_([E1, E2, trend, lc, ST.elev.values[si], ST.lat.values[si], ST.lon.values[si], reg, mon, MEM])); XA = XA[:, ~np.isnan(XA).all(0)]; hE = gb(XA)
g = np.full(RS.shape, np.nan, np.float32); g[date - T0, si] = hE; W = ((dm > 0) & (dm <= 130)).astype(np.float32); o = ~np.isnan(g); nm = np.where(o @ W.T > 0, np.nan_to_num(g) @ W.T / np.maximum(o.astype(np.float32) @ W.T, 1), np.nan)[date - T0, si]; nm = np.where(np.isnan(nm), hE, nm)
EX = c_([L(E1[:, w]), L(E1[:, ev]), L(E1[:, ev - 1]), E1[:, 8:11], lc]); EXS = c_([EX] + [c_([L(E1[:, N * q + w]), E1[:, N * q + 8:N * q + 11]]) for q in (1, 2, 3)])
tc = np.nan_to_num(E1[:, 12] - 273.15); ET = c_([EX, tc, np.abs(tc), np.maximum(tc, 0) * L(E1[:, ev])]) if TG == 'snow' else EX
VAR = {'ECMWF re-tuned': EX, **({'ECMWF re-tuned, with its temperature': ET} if TG == 'snow' else {}), 'Ours: sizes': EXS, 'Ours: model': c_([EX, hE]), 'Ours: all': c_([EXS, hE, nm, np.nan_to_num(trend), MEM])}
def fit(X, V, T): mu, sd = X[V].mean(0), X[V].std(0) + 1e-6; m = LogisticRegression(C=0.5, max_iter=3000).fit((X[V] - mu) / sd, y[V]); f = lambda q: m.predict_proba((X[q] - mu) / sd)[:, 1]; return f(V), f(T)
def csi(a, t): h = (a & t).sum(); return h / max(h + (a & ~t).sum() + (~a & t).sum(), 1)
def yearly(X):
    X = np.nan_to_num(X); p, a = np.full(len(y), np.nan), np.zeros(len(y), bool)
    for Y in range(2022, 2026):
        V = (yr < Y) & (yr >= Y - 2); T = yr == Y
        if T.sum() == 0: continue
        q, p[T] = fit(X, V, T); c = np.unique(np.quantile(q, np.linspace(0.5, 0.9999, 500))); a[T] = p[T] >= c[int(np.argmax([csi(q >= k, y[V]) for k in c]))]
    return p, a
bs = lambda p, T: 1 - np.mean((p[T] - y[T]) ** 2) / np.mean((clim[T] - y[T]) ** 2); v = yr == 2021; b = yr == 2020
pick = {n: round(float(1 - np.mean((fit(np.nan_to_num(X), b, v)[1] - y[v]) ** 2) / np.mean((clim[v] - y[v]) ** 2)), 4) for n, X in VAR.items()}; best = max((n for n in pick if n.startswith('Ours')), key=pick.get); print('EUROPE', TG, 'day', K, 'on 2021:', pick, '->', best)
snow = E1[:, w]; RR = {'ECMWF as issued': (snow, snow >= .5), **{n: yearly(X) for n, X in VAR.items()}}; out = []; rng = np.random.default_rng(0); OPP = 'ECMWF re-tuned, with its temperature' if TG == 'snow' else 'ECMWF re-tuned'
full = ~np.isnan(E1[:, 12]); Q = np.nan_to_num(VAR[OPP]); O = RR[best][0]; P = {}
D_ = np.unique(date); hh = {d: 'na_s' in np.load(f'ens_eu/{dtm.date.fromordinal(int(d)):%Y%m%d}_{K}.npz').files for d in D_}; full = np.array([hh[d] for d in date])
for nm, back in (('two', 2), ('all', 9)):
    p = np.full(len(y), np.nan)
    for Y in range(2022, 2026): T = (yr == Y) & full; p[T] = fit(Q, (yr < Y) & (yr >= Y - back) & full, T)[1]
    P[nm] = p
ok = full & (yr >= 2022)
def calls(p):
    a = np.zeros(len(y), bool)
    for Y in (2023, 2024, 2025): V = ok & (yr < Y); c = np.unique(np.quantile(p[V], np.linspace(.5, .9999, 500))); th = c[int(np.argmax([csi(p[V] >= k, y[V]) for k in c]))]; a[yr == Y] = p[yr == Y] >= th
    return a
for nm, T, T2 in (('2022-2024', ok & (yr <= 2024), ok & (yr >= 2023) & (yr <= 2024)), ('2025', ok & (yr == 2025), ok & (yr == 2025))):
    f = lambda p, a: (bs(p, T), roc_auc_score(y[T], p[T]), csi(a[T2], y[T2])); o = f(O, calls(O)); e = [f(p, calls(p)) for p in P.values()]; b = [max(x[q] for x in e) for q in range(3)]
    print(f'EU snow {K} {nm}: ours {o[0]:.4f} {o[1]:.4f} {o[2]:.4f} | ECMWF best of both {b[0]:.4f} {b[1]:.4f} {b[2]:.4f} |', ['wins' if o[q] > b[q] else 'loses' for q in range(3)], flush=True)
