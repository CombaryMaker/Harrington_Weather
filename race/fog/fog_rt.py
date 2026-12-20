# Dense fog race vs NOAA (16 Dec 2026). Design: Michael Hugh Harrington (Complexity, Sets, cascades, multi-line). Patent Pending.
# Measured values only. Same standard as the hail and tornado races:
#   - inputs out before NOAA's guidance: NOAA HRRR 18 UTC run (complete about 19:30 UTC); NOAA's GFS MOS from the same 18 UTC
#     cycle is out about 22 UTC; no observations after 18 UTC are used; climatology from 2005-2014 station reports;
#   - frozen design; learn 2015-2016 (out-of-fold by year), settings / rescaling / thresholds 2017-2018, BLIND 2019-2024,
#     FINAL TEST 2025 once.
# Target: dense fog tonight - any routine or special ASOS report with visibility below 1/2 mile between 06 and 12 UTC
#   (midnight-6 am Central) the next morning, at 384 long-running airport stations. Nights with fewer than 4 reports are dropped.
# Opponents (NOAA): (1) GFS MOS 18 UTC visibility category at 06/09/12 UTC (category 1 = below 1/2 mile) and obstruction,
#   raw (yes if any category 1) and rescaled; (2) HRRR's own visibility forecast at the station, raw (min below 805 m) and rescaled.
# Ours: data lines per size (station point, ~9 km, ~33 km, ~93 km neighbourhoods): visibility, moisture (dewpoint depression),
#   wind, cloud/ceiling, boundary layer, evening-to-morning flows; Sets (region x season, calm-and-moist regime, station);
#   multi-size Complexity cross-checks between neighbour sizes; climatology.
import numpy as np, pandas as pd, os, glob, time, gc, datetime as dtm
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
t0 = time.time()
def log(*a): print(*a, round(time.time() - t0), 's', flush=True)
def logit(p): p = np.clip(np.asarray(p, np.float32), 1e-6, 1 - 1e-6); return np.log(p / (1 - p)).astype(np.float32)
ST = pd.read_csv('stations.csv'); NS = len(ST); sidx = {s: i for i, s in enumerate(ST.sid)}
days = []; d = dtm.date(2015, 1, 1)
while d <= dtm.date(2025, 12, 31): days.append(d); d += dtm.timedelta(days=1)
D = len(days); dmap = {x: i for i, x in enumerate(days)}
# ---------- truth from ASOS reports ----------
def night_min(files, d0, d1):
    mins = {}; cnts = {}
    for f in files:
        try: A = pd.read_csv(f, usecols=['station', 'valid', 'vsby'])
        except Exception: continue
        A = A.dropna(); A['t'] = pd.to_datetime(A.valid); h = A.t.dt.hour
        A = A[(h >= 6) & (h <= 11) | ((h == 12) & (A.t.dt.minute == 0))]
        A['night'] = (A.t - pd.Timedelta(days=1)).dt.date
        g = A.groupby(['station', 'night']).vsby.agg(['min', 'count'])
        for (s, n), r in g.iterrows():
            if s in sidx and d0 <= n <= d1: mins[(sidx[s], n)] = r['min']; cnts[(sidx[s], n)] = r['count']
    return mins, cnts
mins, cnts = night_min(sorted(glob.glob('asos/20[12][0-9]_*.csv')), days[0], days[-1])
VS = np.full((D, NS), np.nan, np.float32)
for (s, n), v in mins.items():
    if n in dmap and cnts[(s, n)] >= 4: VS[dmap[n], s] = v
truth_ok = ~np.isnan(VS); Y = VS < 0.5
# climatology 2005-2014 (station x month), smoothed toward the all-station month mean
cm_, cc_ = night_min(sorted(glob.glob('asos/200[5-9]_*.csv') + glob.glob('asos/201[0-4]_*.csv')), dtm.date(2005, 1, 1), dtm.date(2014, 12, 31))
num = np.zeros((13, NS)); den = np.zeros((13, NS))
for (s, n), v in cm_.items():
    if cc_[(s, n)] >= 4: num[n.month, s] += v < 0.5; den[n.month, s] += 1
allm = num.sum(1) / np.maximum(den.sum(1), 1); CLIM = (num + 20 * allm[:, None]) / (den + 20)
log('station-nights with truth', int(truth_ok.sum()), 'dense fog nights', int(Y[truth_ok].sum()), '| climatology nights 2005-2014', int(den.sum()))
# ---------- HRRR 18 UTC features ----------
H = np.full((D, NS, 168), np.nan, np.float32)
for i, x in enumerate(days):
    f = f'hrrr_fog/{x:%Y%m%d}.npy'
    if os.path.exists(f): H[i] = np.load(f)
hr_ok = ~np.isnan(H[:, :, 140]).all(1)
ENV = ['T2', 'Td2', 'U10', 'V10', 'LCDC', 'HPBL', 'CEIL']; EH = [6, 9, 12, 15, 18]
# HRRR ran only to 15 hours before mid-2016, so OUR model uses only hours present in every year (f06-f15; visibility f12-f15).
# NOAA's raw HRRR opponent keeps every hour it actually issued.
EHL = [6, 9, 12, 15]; VHL = range(12, 16)
def env(f, h, q): return H[:, :, (EH.index(h) * 7 + ENV.index(f)) * 4 + q]
def vis(h, q): return H[:, :, 140 + (h - 12) * 4 + q]
# ---------- NOAA opponents ----------
MOS = np.full((D, NS, 3), np.nan, np.float32); MFG = np.zeros((D, NS, 3), np.float32)
for f in glob.glob('mos/K*_*.csv'):
    s = f.split('/')[-1][1:4]
    if s not in sidx: continue
    try: A = pd.read_csv(f)
    except Exception: continue
    if A.empty: continue
    A['rt'] = pd.to_datetime(A.runtime); A['ft'] = pd.to_datetime(A.ftime); A['lead'] = ((A.ft - A.rt).dt.total_seconds() / 3600).round()
    for lead, k in ((12, 0), (15, 1), (18, 2)):
        B_ = A[A.lead == lead]
        for rt, v, o in zip(B_.rt.dt.date, pd.to_numeric(B_.vis, errors='coerce'), B_.obv.astype(str)):
            if rt in dmap: MOS[dmap[rt], sidx[s], k] = v; MFG[dmap[rt], sidx[s], k] = 1.0 if o.strip() == 'FG' else 0.0
mos_ok = ~np.isnan(MOS).any(2)
log('MOS station-nights', int(mos_ok.sum()), '| HRRR days', int(hr_ok.sum()), 'of', D)
# ---------- rows ----------
di, si = np.nonzero(truth_ok & hr_ok[:, None]); N = len(di)
yr = np.array([x.year for x in days])[di]; mon = np.array([x.month for x in days])[di]
y = Y[di, si]
ok = mos_ok[di, si]
tr = (yr >= 2015) & (yr <= 2016); va = (yr >= 2017) & (yr <= 2018) & ok; te = (yr >= 2019) & (yr <= 2024) & ok; fin = (yr == 2025) & ok
SMOKE = os.environ.get('SMOKE') == '1'
if SMOKE: te = va.copy(); fin = va.copy()
clim = CLIM[mon, si].astype(np.float32)
lat = ST.lat.values[si]; lon = ST.lon.values[si]; elev = ST.elev.values[si].astype(np.float32)
reg = (np.digitize(lat, [33, 40]) * 4 + np.digitize(lon, [-110, -97, -85])).astype(np.float32); sea = (np.digitize(mon, [3, 6, 9, 12]) % 4).astype(np.float32)
log('rows', N, 'learn', int(tr.sum()), 'choose', int(va.sum()), 'blind', int(te.sum()), 'final', int(fin.sum()), 'fog rate', round(float(y.mean()), 4))
def R(a): return a[di, si]
def dep(h, q): return R(env('T2', h, q) - env('Td2', h, q))
def wsp(h, q): return R(np.hypot(env('U10', h, q), env('V10', h, q)))
def size_lines(q):
    L = {}
    L['visibility'] = np.column_stack([np.log1p(np.maximum(R(vis(h, q)), 0)) for h in VHL] +
                                      [np.log1p(np.maximum(np.nanmin(np.stack([R(vis(h, q)) for h in VHL]), 0), 0)),
                                       np.sum(np.stack([R(vis(h, q)) < 805 for h in VHL]), 0), np.sum(np.stack([R(vis(h, q)) < 3200 for h in VHL]), 0)])
    L['moisture'] = np.column_stack([dep(h, q) for h in EHL] + [R(env('Td2', h, q)) - 273.15 for h in EHL])
    L['wind'] = np.column_stack([wsp(h, q) for h in EHL])
    L['cloud'] = np.column_stack([R(env('LCDC', h, q)) for h in EHL] + [np.log1p(np.maximum(R(env('CEIL', h, q)), 0)) for h in EHL])
    L['boundary'] = np.column_stack([R(env('HPBL', h, q)) for h in EHL])
    L['flow'] = np.column_stack([dep(15, q) - dep(6, q), dep(12, q) - dep(6, q), wsp(15, q) - wsp(6, q), R(env('T2', 15, q) - env('T2', 6, q)),
                                 R(env('LCDC', 15, q) - env('LCDC', 6, q)), R(vis(15, q) - vis(12, q))])
    return {k: v.astype(np.float32) for k, v in L.items()}
regime = (np.digitize(np.nan_to_num(dep(12, 0), nan=9), [1.0, 3.0]) * 2 + (np.nan_to_num(wsp(12, 0), nan=9) < 3)).astype(np.float32)
def hgb(Xa, t, sel):
    return HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_leaf_nodes=24, min_samples_leaf=200, l2_regularization=2.0,
                                          categorical_features=[Xa.shape[1] - 2, Xa.shape[1] - 1], early_stopping=False, random_state=0).fit(Xa[sel], t[sel])
def oof(Xa, t):
    p = np.zeros(len(t), np.float32)
    for yv in (2015, 2016):
        r_ = tr & (yr == yv)
        if r_.sum() == 0 or t[tr & (yr != yv)].sum() < 20: continue
        p[r_] = hgb(Xa, t, tr & (yr != yv)).predict_proba(Xa[r_])[:, 1]
    r_ = ~tr; p[r_] = hgb(Xa, t, tr).predict_proba(Xa[r_])[:, 1]; return p
def sets_cascade(Z, t, base):
    out = base.copy()
    for g in np.unique(Z[:, -1]):
        m = Z[:, -1] == g
        for yv in (2015, 2016, None):
            trm = tr & m & ((yr != yv) if yv else True); r_ = (m & tr & (yr == yv)) if yv else (m & ~tr)
            npos = t[trm].sum()
            if npos < 30 or r_.sum() == 0: continue
            mu, sd = Z[trm, :-1].mean(0), Z[trm, :-1].std(0) + 1e-6
            lr = LogisticRegression(C=0.5, max_iter=3000).fit((Z[trm, :-1] - mu) / sd, t[trm]); a = npos / (npos + 200.0)
            out[r_] = a * lr.predict_proba((Z[r_, :-1] - mu) / sd)[:, 1] + (1 - a) * base[r_]
    return out
lc = np.log(clim + 1e-4).astype(np.float32)
P = {}
CACHE = 'fog_sizes_SMOKE.npz' if SMOKE else 'fog_sizes.npz'
if os.path.exists(CACHE) and os.environ.get('RESUME') == '1':
    Z_ = np.load(CACHE); P = {q: Z_[f'p{q}'] for q in range(4)}; log('size forecasts loaded from cache')
for q, name in ((0, 'point'), (1, '9 km'), (2, '33 km'), (3, '93 km')):
    if q in P: continue
    LP = {k: oof(np.column_stack([v, lc, elev, reg, sea]).astype(np.float32), y) for k, v in size_lines(q).items()}
    lg = np.column_stack([logit(p) for p in LP.values()])
    pc = oof(np.column_stack([lg, lc, regime, reg]).astype(np.float32), y)
    ps = sets_cascade(np.column_stack([lg, lc, regime]).astype(np.float32), y, pc)
    ps = sets_cascade(np.column_stack([lg, lc, reg * 4 + sea]).astype(np.float32), y, ps)
    P[q] = ps
    try: log(f'size {name}: lines', {k: round(roc_auc_score(y[te], p[te]), 3) for k, p in LP.items()}, 'stack AUC', round(roc_auc_score(y[te], ps[te]), 4))
    except Exception: log(f'size {name} done')
np.savez(CACHE, **{f'p{q}': P[q] for q in range(4)})
cx = np.column_stack([logit(P[q]) for q in range(4)] + [logit(P[0]) - logit(P[1]), logit(P[1]) - logit(P[2]), logit(P[2]) - logit(P[3]), lc])
def lfit(Fx, t, V):
    Fx = np.nan_to_num(np.asarray(Fx, np.float32)); mu, sd = Fx[V].mean(0), Fx[V].std(0) + 1e-6
    return LogisticRegression(C=0.5, max_iter=3000).fit((Fx[V] - mu) / sd, t[V]).predict_proba((Fx - mu) / sd)[:, 1].astype(np.float32)
mos = MOS[di, si]; mfg = MFG[di, si]
mos_raw = (np.nanmin(mos, 1) <= 1).astype(np.float32)
mos_feat = np.column_stack([np.nanmin(mos, 1), np.nanmean(mos, 1), mos[:, 0], mos[:, 1], mos[:, 2], mfg.max(1), (np.nanmin(mos, 1) <= 1)])
hv = np.nanmin(np.stack([R(vis(h, 0)) for h in range(12, 19)]), 0); hrrr_raw = (hv < 805).astype(np.float32)
hrrr_feat = np.column_stack([np.log1p(np.maximum(np.nan_to_num(hv, nan=20000), 0)), hrrr_raw])
p_mos = lfit(mos_feat, y, va); p_hrrr = lfit(hrrr_feat, y, va); p_ours = lfit(cx, y, va); p_both = lfit(np.column_stack([mos_feat, cx]), y, va)
def _csi(w, yt):
    h = (w & yt).sum(); return h / max(h + (w & ~yt).sum() + (~w & yt).sum(), 1)
def scores(p, name, Tm, binary=False):
    yt = y[Tm]; brier = np.mean((p[Tm] - yt) ** 2); bc = np.mean((clim[Tm] - yt) ** 2)
    if binary: th = 0.5
    else:
        cand = np.unique(np.quantile(p[va], np.linspace(0.8, 0.9999, 400))); th = max(cand, key=lambda t: _csi(p[va] >= t, y[va]))
    w = p[Tm] >= th; hits = (w & yt).sum(); fa = (w & ~yt).sum(); miss = (~w & yt).sum()
    return dict(method=name, AUC=round(roc_auc_score(yt, p[Tm]), 4), Brier_skill_vs_climatology=round(1 - brier / bc, 4),
                CSI=round(hits / max(hits + fa + miss, 1), 4), hit_rate=round(hits / max(hits + miss, 1), 4),
                false_alarm_ratio=round(fa / max(hits + fa, 1), 4), hits=int(hits), false_alarms=int(fa), misses=int(miss))
Rw = []
for per, Tm in (('BLIND 2019-2024', te), ('FINAL 2025', fin)):
    Rw.append(scores(clim, f'{per}: Climatology (station x month)', Tm))
    Rw.append(scores(mos_raw, f'{per}: NOAA GFS MOS 18Z, raw (category 1 any time 06-12Z)', Tm, binary=True))
    Rw.append(scores(p_mos, f'{per}: NOAA GFS MOS 18Z, rescaled', Tm))
    Rw.append(scores(hrrr_raw, f'{per}: NOAA HRRR 18Z visibility, raw (below 805 m)', Tm, binary=True))
    Rw.append(scores(p_hrrr, f'{per}: NOAA HRRR 18Z visibility, rescaled', Tm))
    Rw.append(scores(P[0], f'{per}: Ours, station point only', Tm))
    Rw.append(scores(p_ours, f'{per}: Ours, multi-size Complexity', Tm))
    Rw.append(scores(p_both, f'{per}: NOAA MOS + ours', Tm))
df = pd.DataFrame(Rw); pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 70)
print('\n=== DENSE FOG RACE ==='); print(df.to_string(index=False)); df.to_csv('fog_rt_SMOKE.csv' if SMOKE else 'fog_rt.csv', index=False)
log('done')
