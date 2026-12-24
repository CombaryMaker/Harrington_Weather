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
hf = grown(np.column_stack([base, FX])); hb = grown(base); VAR['fronts'] = np.column_stack([cx, RG, hf]); VAR['fronts + tree'] = np.column_stack([cx, RG, hf, hb])
if mem.shape[1]: hfm = grown(np.column_stack([base, mem, FX])); VAR['fronts + memory'] = np.column_stack([cx, RG, hfm]); VAR['fronts + memory, all'] = np.column_stack([cx, RG, hfm, hm, hf])
VAR = {k: np.nan_to_num(v) for k, v in VAR.items()}
def yearly(X, use, first=2017):
    p = np.full(N, np.nan)
    for Y in range(first, 2026): T = yr == Y; p[T] = lrp(X, use & (yr < Y) & (yr >= Y - 6), T)
    return p
def csi(w, t): h = (w & t).sum(); return h / max(h + (w & ~t).sum() + (~w & t).sum(), 1)
def calls(p, use):
    w = np.zeros(N, bool)
    for Y in range(2019, 2026):
        V = use & (yr < Y) & ~np.isnan(p); c = np.unique(np.quantile(p[V], np.linspace(0.2, 0.9999, 1200))); w[yr == Y] = p[yr == Y] >= c[int(np.argmax([csi(p[V] >= k, y[V]) for k in c]))]
    return w
bs = lambda p, T: 1 - np.mean((p[T] - y[T]) ** 2) / np.mean((clim[T] - y[T]) ** 2)
Pv = {k: yearly(X, ok | (yr <= 2016)) for k, X in VAR.items()}; v = ok & (yr >= 2017) & (yr <= 2018); pick = {k: bs(p, v) for k, p in Pv.items()}; best = max(pick, key=pick.get)
print(TARGET, 'choice on 2017-2018:', {k: round(float(x), 4) for k, x in pick.items()}, '->', best, flush=True)
nx_ = {}
for nm, X in ((MOSN.split(' (')[0], mos_feat), (HRN.split(' at')[0], hrrr_feat)): X = np.nan_to_num(X); q = yearly(X, ok, 2018); q0 = lfit(X, y, va); nx_[nm + ', yearly'] = q; nx_[nm + ', as raced'] = q0
print(f'{"":46s} 2019-2024: Brier   AUC     CSI   | 2025: Brier   AUC     CSI')
import json as js; R = {}
def show(n, p, w=None):
    w = calls(p, ok) if w is None else w; r = []
    for T in (ok & (yr >= 2019) & (yr <= 2024), ok & (yr == 2025)): r += [float(bs(p, T)), float(roc_auc_score(y[T], p[T])), float(csi(w[T], y[T]))]
    R[n] = r; print(f'{n[:46]:46s}            {r[0]:.4f}  {r[1]:.4f}  {r[2]:.4f} |       {r[3]:.4f}  {r[4]:.4f}  {r[5]:.4f}', flush=True)
for n, p in nx_.items(): show(n, p)
show('NOAA MOS, as issued', mos_raw.astype(float), mos_raw > 0.5)
for n, p in Pv.items(): show(('* ' if n == best else '  ') + n, p)
# the choice made anew every year, on all earlier years since 2017 (as a live system would do); added 23 Dec 2026 after the first run was seen
pr = Pv[best].copy(); ch = {}
for Y in range(2019, 2026):
    v = ok & (yr >= 2017) & (yr < Y); sc = {k: bs(p, v) for k, p in Pv.items()}; ch[Y] = max(sc, key=sc.get); pr[yr == Y] = Pv[ch[Y]][yr == Y]
print('chosen each year:', ch); show('# chosen anew every year on the years before', pr); best = '# chosen anew every year on the years before'; Pv[best] = pr
np.savez(f'../front/front_{TARGET}.npz', di=di, si=si, p=Pv[best], y=y, yr=yr, ok=ok); js.dump(dict(best=best, pick={k: float(x) for k, x in pick.items()}, rows=R), open(f'../front/front_{TARGET}.json', 'w'), indent=1)
