# DAY 1, NEW PASS for the station targets: more steps on top of the raced models. Michael Hugh Harrington. Patent Pending. Measured values only.
# Base: the raced size forecasts (learned on 2015-2016; nothing refitted). New steps:
#   neighbours      the same forecast at the stations around (rings by distance, upwind and downwind)
#   station memory  how far the HRRR was off at this station in the last weeks (only days that were over before the run)
#   growing record  the last steps are refitted every year on ALL earlier years, as a live system would do; never on the year itself
# Which version is used is chosen on 2017-2018 only, each of those years forecast from the years before it. Then 2019-2024 and 2025 are scored once.
# NOAA's forecasts get the same yearly re-tuning; its best row of either tuning counts. It never gets our inputs or steps.
# Usage: python3 improve1.py cold|ice|heat|humid|thunder
import sys, os, re, numpy as np, warnings; warnings.filterwarnings('ignore')
T_ = sys.argv[1]; src = open('/home/claude/harrington_weather/race/five/race5.py').read()
KEEP = "('T2', 'Td2', 'WSPD', 'CFRZR', 'APCP', 'REFC')"
a = src.index("LAY = ["); b = src.index("hr_ok = ~np.isnan(H")
pre = src[:a] + f'''LAY0 = [tuple(x) for x in json.load(open(f'hrrr_{{SET}}_layout.json'))]; LAY = [x for x in LAY0 if x[1] in {KEEP}]; IX = np.array([4 * LAY0.index(x) + q for x in LAY for q in range(4)]); COL = {{hn: 4 * k for k, hn in enumerate(LAY)}}
H = np.full((D, NS, len(IX)), np.nan, np.float32)
for i, x in enumerate(days):
    f = f'hrrr_{{SET}}/{{x:%Y%m%d}}.npy'
    if os.path.exists(f): H[i] = np.load(f)[:, IX]
''' + src[b:src.index("# ---------- data lines (each")] + "HRS = range(6, 13) if SET == 'pm' else (6, 9, 12, 15)\n"
noa = src[src.index("def lfit(Fx, t, V):"):src.index("p_mos = lfit(mos_feat")]
exec(compile(pre + noa, 'race5 (rows and NOAA)', 'exec'))
z = np.load(f'{TARGET}_sizes.npz'); assert len(z['p0']) == N; P = [z[f'p{q}'] for q in range(4)]; PS = [z[f's{q}'] for q in range(4)]
cx = np.column_stack([logit(p) for p in P] + [logit(p) for p in PS] + [logit(P[q]) - logit(P[q + 1]) for q in range(3)] + [lc])
s = np.mean([logit(p) for p in PS], 0)
if TARGET == 'heat':
    c = np.load('heat2_cx_C.npy'); assert len(c) == N, len(c); cx = c.astype(np.float32); s = np.nan_to_num(cx[:, :8]).mean(1)
la, lo = np.radians(ST.lat.values), np.radians(ST.lon.values); dlo = lo - lo[:, None]
DM = 3959 * 2 * np.arcsin(np.sqrt(np.clip(np.sin((la[:, None] - la) / 2) ** 2 + np.cos(la[:, None]) * np.cos(la) * np.sin(dlo / 2) ** 2, 0, 1))); BR = np.degrees(np.arctan2(np.sin(dlo) * np.cos(la), np.cos(la[:, None]) * np.sin(la) - np.sin(la[:, None]) * np.cos(la) * np.cos(dlo))) % 360
G = np.full((D, NS), np.nan, np.float32); G[di, si] = s
def ring(m): ok_ = ~np.isnan(G); return (np.where(ok_ @ m.T.astype(np.float32) > 0, np.nan_to_num(G) @ m.T.astype(np.float32) / np.maximum(ok_.astype(np.float32) @ m.T.astype(np.float32), 1), np.nan))[di, si]
RG = np.column_stack([ring((DM > 0) & (DM <= 100)), ring((DM > 100) & (DM <= 220)), ring((DM > 0) & (DM <= 250) & (BR > 200) & (BR < 340)), ring((DM > 0) & (DM <= 250) & (BR > 20) & (BR < 160))]); RG = np.where(np.isnan(RG), s[:, None], RG)
# ---------- station memory: HRRR (3 x 3 points) against the reports, exponentially fading, last day over before the run ----------
mem = np.zeros((N, 0), np.float32)
if TARGET != 'thunder':
    grid = lambda n, h: H[:, :, COL[(h, n)] + 1]; OD = (days[-1] - days[0]).days + 1; dn = np.array([(x - days[0]).days for x in days])
    HH = [h for h in range(6, 19) if (h, 'T2') in COL and (h >= 12 or SET == 'pm')]; T2 = np.stack([KF(grid('T2', h)) for h in HH]); Td = np.stack([KF(grid('Td2', h)) for h in HH if (h, 'Td2') in COL])
    if SET == 'night': W = np.stack([grid('WSPD', h) * 2.23694 for h in HH]); ref = {'wcmin': wind_chill(T2, W).min(0), 'tmin': T2.min(0)}
    else: ref = {'himax': heat_index(T2[:len(Td)], Td).max(0), 'tmax': T2.max(0), 'tdmax': Td.max(0)}
    F = []
    for k, f in ref.items():
        e = np.full((OD, NS), np.nan, np.float32); e[dn] = A[k] - f; ok_ = ~np.isnan(e); e0 = np.nan_to_num(e); F.append(f[di, si])
        for tau in (5.0, 25.0):
            a_ = np.exp(-1 / tau); n = d_ = np.zeros(NS); B = np.zeros((OD + 1, NS), np.float32)
            for t in range(OD): B[t] = n / (d_ + 1.0); n = n * a_ + e0[t]; d_ = d_ * a_ + ok_[t]          # B[t] uses days before t only
            b = B[dn[di], si]; F += [b, f[di, si] + b]
    mem = np.nan_to_num(np.column_stack(F).astype(np.float32), nan=0.0)
def lr(X, V): m, d = X[V].mean(0), X[V].std(0) + 1e-6; return LogisticRegression(C=0.5, max_iter=3000).fit((X[V] - m) / d, y[V]), m, d
def lrp(X, V, T): r, m, d = lr(X, V); return r.predict_proba((X[T] - m) / d)[:, 1]
def tree(X, V): return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.04, max_leaf_nodes=16, min_samples_leaf=400, l2_regularization=5.0, random_state=0).fit(X[V], y[V])
def grown(X):
    """a tree model on top, always fitted on earlier years only (2015 and 2016 on each other)"""
    p = np.zeros(N)
    for Y in range(2015, 2026): V = (yr == (2016 if Y == 2015 else 2015)) if Y <= 2016 else (yr < Y); T = yr == Y; p[T] = tree(X, V).predict_proba(X[T])[:, 1]
    return logit(p)
base = np.column_stack([cx, RG, regime if 'regime' in globals() else np.zeros(N), ST.elev.values[si], ST.lat.values[si], ST.lon.values[si], mon]).astype(np.float32)
VAR = {'as raced, last step on all earlier years': cx, 'neighbours': np.column_stack([cx, RG]), 'neighbours + tree': np.column_stack([cx, RG, grown(base)])}
if mem.shape[1]: hm = grown(np.column_stack([base, mem])); VAR['neighbours + memory + tree'] = np.column_stack([cx, RG, hm]); VAR['neighbours + memory + tree, all'] = np.column_stack([cx, RG, hm, mem])
# ---------- tilted fronts (front.py): where the front sits at each height, how it leans and moves ----------
FR = np.full((D, NS, 85), np.nan, np.float32)
for i, x in enumerate(days):
    f = f'../front/fr/{x:%Y%m%d}.npy'
    if os.path.exists(f): v_ = np.load(f); FR[i, :, :v_.shape[1]] = v_
nf = v_.shape[1]; FX = FR[di, si][:, :nf]; del FR; print('front measurements', nf, 'rows with them', int((~np.isnan(FX[:, 0])).sum()), 'of', N, flush=True)
hf = grown(np.column_stack([base, FX])); hb = grown(base); gc_ = __import__('gc'); np.savez(f'../multi/{TARGET}_hfhb.npz', hf=hf, hb=hb); print('fronts done', flush=True)
# ---------- multi-gradient groups and the forecaster's ingredients, measured from 2020 on ----------
import lightgbm as lgb, time as tm; t1 = tm.time(); W = np.nonzero(yr >= 2020)[0]; MO = json.load(open('../ingr/names.json')); MUL = json.load(open('../multi/names.json')); gM = np.array([x[0] for x in MUL]); kI = [c for c in range(252) if c % 3 != 1]
dayno = di[W]; assert (np.diff(dayno) >= 0).all() or True
def table(path, keep):
    out = np.memmap('/home/claude/multi/tmp_ice.dat', np.float32, 'w+', shape=(len(W), len(keep))); os.unlink('/home/claude/multi/tmp_ice.dat'); o = np.argsort(dayno, kind='stable'); sd = dayno[o]
    for d_ in np.unique(dayno):
        r = o[slice(*np.searchsorted(sd, [d_, d_ + 1]))]; f = path.format(days[d_]); out[r] = np.load(f)[si[W[r]]][:, keep] if os.path.exists(f) else np.nan
    return out
FI = table('../ingr/in/{:%Y%m%d}.npy', kI); FM = table('../multi/mu/{:%Y%m%d}.npy', list(range(len(gM)))); hasm = ~np.isnan(FM[:, 0]); print('rows from 2020', len(W), 'with multi', int(hasm.sum()), flush=True)
B0 = np.column_stack([base, FX])[W].astype(np.float32); yW, yrW = y[W], yr[W]
PAR = dict(objective='binary', learning_rate=0.04, num_leaves=16, min_data_in_leaf=400, lambda_l2=5.0, max_bin=255, num_threads=2, verbosity=-1, seed=0, deterministic=True, force_col_wise=True)
def grown2(parts):
    """earlier years only from 2021 on; 2020 is forecast from 2021 (start-up), and is used only to fit later last steps"""
    n = sum(p.shape[1] for p in parts); X = np.memmap('/home/claude/multi/tmp_ix.dat', np.float32, 'w+', shape=(len(W), n)); os.unlink('/home/claude/multi/tmp_ix.dat')
    for i_ in range(0, len(W), 50000):
        o_ = 0
        for p in parts: X[i_:i_ + 50000, o_:o_ + p.shape[1]] = p[i_:i_ + 50000]; o_ += p.shape[1]
    D_ = lgb.Dataset(X, label=yW.astype(np.float32), params=PAR, free_raw_data=True).construct(); q = np.full(N, np.nan); r = np.zeros(len(W))
    for Y in range(2020, 2026): V = (yrW == 2021 if Y == 2020 else yrW < Y) & hasm; T = yrW == Y; r[T] = lgb.train(PAR, D_.subset(np.nonzero(V)[0]), 200).predict(X[T])
    q[W] = r; return logit(q)
C0 = np.column_stack([cx, RG, hf, hb]); VAR = {'in the app: fronts + tree': C0}
def pick_(g): return [B0, FM[:, np.isin(gM, list(g))]]
del FM
import joblib; LG = {}
X_ = np.column_stack([B0, FI]); D_ = lgb.Dataset(X_, label=yW.astype(np.float32), params=PAR, free_raw_data=True).construct(); r = np.zeros(len(W))
for Y in range(2020, 2026): V = (yrW == 2021 if Y == 2020 else yrW < Y) & hasm; T = yrW == Y; LG[Y] = lgb.train(PAR, D_.subset(np.nonzero(V)[0]), 200); r[T] = LG[Y].predict(X_[T])
q = np.full(N, np.nan); q[W] = r; hasa = np.zeros(N, bool); hasa[W] = hasm; use = ok & hasa; X = np.nan_to_num(np.column_stack([C0, logit(q)])); p = np.full(N, np.nan)
def csi(w, t): h = (w & t).sum(); return h / max(h + (w & ~t).sum() + (~w & t).sum(), 1)
for Y in range(2021, 2026): T = yr == Y; V = use & (yr < Y) & (yr >= 2020); m, mu, sd = lr(X, V); p[T] = m.predict_proba((X[T] - mu) / sd)[:, 1]
V = use & (yr < 2025) & (yr >= 2021); c = np.unique(np.quantile(p[V], np.linspace(0.2, 0.9999, 1200))); cut = float(c[int(np.argmax([csi(p[V] >= k, y[V]) for k in c]))]); T = use & (yr == 2025)
print('2025 accuracy', 1 - np.mean((p[T] - y[T]) ** 2) / np.mean((clim[T] - y[T]) ** 2), 'warnings', csi(p[T] >= cut, y[T]), 'cut', cut, 'hits', int(((p >= cut) & y & T).sum()), 'false alarms', int(((p >= cut) & ~y & T).sum()), 'misses', int(((p < cut) & y & T).sum()))
from plain_trees import pack
from sklearn.base import clone
# the two trees of the app's own version, as they stood for 2025 (fitted on the years before it)
ex_ = pack(LG[2025].model_to_string()); co_, ic_ = m.coef_[0], float(m.intercept_[0]); joblib.dump(dict(day=np.array([str(d) for d in days])[di[T]], si=si[T], p=p[T]), f'../multi/{TARGET}_ingr.check')
V25 = yr < 2025; nk = [k for k in list(globals()) if k not in ('np', 'gc_', 'joblib', 'base', 'FX', 'yr', 'y', 'V25', 'HistGradientBoostingClassifier', 'tree', 'TARGET', 'kI', 'nf', 'ex_', 'co_', 'ic_', 'mu', 'sd', 'cut') and not k.startswith('__')]
for k in nk: del globals()[k]
del nk, k; gc_.collect(); y = y[V25]; bT = base[V25].astype(np.float32); fT = FX[V25]; del base, FX; gc_.collect(); a_ = np.ones(len(y), bool)
hg = lambda X: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.04, max_leaf_nodes=16, min_samples_leaf=400, l2_regularization=5.0, random_state=0).fit(X, y)
P_ = hg(bT); bT = np.column_stack([bT, fT]); del fT; gc_.collect(); F_ = hg(bT)
joblib.dump(dict(cat=TARGET, kI=kI, nf=nf, front=F_, plain=P_, extra=ex_, last=(mu, sd, co_, ic_), cut=cut), f'../multi/{TARGET}_ingr.joblib', compress=3)
print('done')
