# Heavy rain race vs NOAA (16 Dec 2026). Design: Michael Hugh Harrington (Complexity, Sets, cascades, multi-line). Patent Pending.
# Measured values only. Same standard as hail / fog: inputs out before NOAA's guidance (NOAA HRRR 18 UTC run, complete about
# 19:30 UTC; NOAA's GFS MOS from the same 18 UTC cycle is out about 22 UTC); climatology from 2005-2014 station reports;
# frozen design; learn 2015-2016 (out-of-fold by year), settings / rescaling / thresholds 2017-2018, BLIND 2019-2024, FINAL 2025 once.
# Target: heavy rain tonight - at least 0.50 inch in the 6 hours 00-06 UTC (6 pm - midnight Central; sum of the routine hourly
#   ASOS gauge reports; nights with fewer than 5 reports dropped), 384 long-running airport stations. (GFS MOS from the 18 UTC
#   cycle gives its first rain category for exactly this 00-06 UTC window.)
# Opponents (NOAA): (1) GFS MOS 18 UTC: 6-hour precipitation amount category (q06) and chance (p06) for 00-06 UTC,
#   raw (yes if the category is 0.50 inch or more) and rescaled; (2) HRRR's own 00-06 UTC rainfall at the station, raw
#   (0.50 inch or more) and rescaled.
# Ours: data lines per size (station point, ~9, ~33, ~93 km): rain amounts through the night, moisture (precipitable water,
#   dewpoint), instability (CAPE), storms (composite reflectivity), wind, flows; Sets (region x season, moisture x instability
#   regime); multi-size Complexity cross-checks; climatology.
import numpy as np, pandas as pd, os, glob, time, datetime as dtm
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
def night_sum(files, d0, d1):
    out = {}
    for f in files:
        try: A = pd.read_csv(f, usecols=['station', 'valid', 'p01i'])
        except Exception: continue
        A['t'] = pd.to_datetime(A.valid); A['p'] = pd.to_numeric(A.p01i, errors='coerce').fillna(0.0)
        sh = A.t - pd.Timedelta(minutes=1)                                     # 00:01 .. 06:00 on day D+1 -> night D (window 00-06 UTC)
        A = A[sh.dt.hour < 6]; A['night'] = (sh[sh.dt.hour < 6] - pd.Timedelta(days=1)).dt.date
        g = A.groupby(['station', 'night']).p.agg(['sum', 'count'])
        for (s, n), r in g.iterrows():
            if s in sidx and d0 <= n <= d1: out[(sidx[s], n)] = (r['sum'], r['count'])
    return out
ns = night_sum(sorted(glob.glob('asos/20[12][0-9]_*.csv')), days[0], days[-1])
RS = np.full((D, NS), np.nan, np.float32)
for (s, n), (v, c) in ns.items():
    if n in dmap and c >= 5: RS[dmap[n], s] = v
truth_ok = ~np.isnan(RS); Y = RS >= 0.5
cn = night_sum(sorted(glob.glob('asos/200[5-9]_*.csv') + glob.glob('asos/201[0-4]_*.csv')), dtm.date(2005, 1, 1), dtm.date(2014, 12, 31))
num = np.zeros((13, NS)); den = np.zeros((13, NS))
for (s, n), (v, c) in cn.items():
    if c >= 5: num[n.month, s] += v >= 0.5; den[n.month, s] += 1
allm = num.sum(1) / np.maximum(den.sum(1), 1); CLIM = (num + 20 * allm[:, None]) / (den + 20)
log('station-nights with truth', int(truth_ok.sum()), 'heavy rain nights', int(Y[truth_ok].sum()), '| climatology nights', int(den.sum()))
H = np.full((D, NS, 112), np.nan, np.float32)
for i, x in enumerate(days):
    f = f'hrrr_rain/{x:%Y%m%d}.npy'
    if os.path.exists(f): H[i] = np.load(f)
hr_ok = ~np.isnan(H[:, :, (3 * 7 + 0) * 4]).all(1)
ENV = ['APCP', 'PWAT', 'CAPE', 'REFC', 'Td2', 'U10', 'V10']; EH = [3, 6, 9, 12]
def env(f, h, q): return H[:, :, (EH.index(h) * 7 + ENV.index(f)) * 4 + q]
MQ = np.full((D, NS, 1), np.nan, np.float32); MP = MQ.copy()
for f in glob.glob('mos/K*_*.csv'):
    s = f.split('/')[-1][1:4]
    if s not in sidx: continue
    try: A = pd.read_csv(f)
    except Exception: continue
    if A.empty: continue
    A['rt'] = pd.to_datetime(A.runtime); A['lead'] = ((pd.to_datetime(A.ftime) - A.rt).dt.total_seconds() / 3600).round()
    for lead, k in ((12, 0),):
        B_ = A[A.lead == lead]
        for rt, q, p in zip(B_.rt.dt.date, pd.to_numeric(B_.q06, errors='coerce'), pd.to_numeric(B_.p06, errors='coerce')):
            if rt in dmap: MQ[dmap[rt], sidx[s], k] = q; MP[dmap[rt], sidx[s], k] = p
mos_ok = ~np.isnan(MQ).any(2) & ~np.isnan(MP).any(2)
log('MOS station-nights', int(mos_ok.sum()), '| HRRR days', int(hr_ok.sum()), 'of', D)
di, si = np.nonzero(truth_ok & hr_ok[:, None]); N = len(di)
yr = np.array([x.year for x in days])[di]; mon = np.array([x.month for x in days])[di]; y = Y[di, si]; ok = mos_ok[di, si]
tr = (yr >= 2015) & (yr <= 2016); va = (yr >= 2017) & (yr <= 2018) & ok; te = (yr >= 2019) & (yr <= 2024) & ok; fin = (yr == 2025) & ok
SMOKE = os.environ.get('SMOKE') == '1'
if SMOKE: te = va.copy(); fin = va.copy()
clim = CLIM[mon, si].astype(np.float32); lc = np.log(clim + 1e-4).astype(np.float32)
lat = ST.lat.values[si]; lon = ST.lon.values[si]; elev = ST.elev.values[si].astype(np.float32)
reg = (np.digitize(lat, [33, 40]) * 4 + np.digitize(lon, [-110, -97, -85])).astype(np.float32); sea = (np.digitize(mon, [3, 6, 9, 12]) % 4).astype(np.float32)
log('rows', N, 'learn', int(tr.sum()), 'choose', int(va.sum()), 'blind', int(te.sum()), 'final', int(fin.sum()), 'heavy-rain rate', round(float(y.mean()), 4))
def R(a): return a[di, si]
def size_lines(q):
    L = {}
    L['rain'] = np.column_stack([np.log1p(np.maximum(R(env('APCP', h, q)), 0)) for h in EH] + [np.log1p(np.maximum(R(env('APCP', 12, q)) - R(env('APCP', 6, q)), 0)),
                                 np.log1p(np.maximum(R(env('APCP', 9, q)) - R(env('APCP', 6, q)), 0)), np.log1p(np.maximum(R(env('APCP', 12, q)) - R(env('APCP', 9, q)), 0))])
    L['moisture'] = np.column_stack([R(env('PWAT', h, q)) for h in EH] + [R(env('Td2', h, q)) for h in EH])
    L['instability'] = np.column_stack([np.log1p(np.maximum(R(env('CAPE', h, q)), 0)) for h in EH])
    L['storms'] = np.column_stack([R(env('REFC', h, q)) for h in EH])
    L['wind'] = np.column_stack([R(env('U10', h, q)) for h in EH] + [R(env('V10', h, q)) for h in EH])
    L['flow'] = np.column_stack([R(env('PWAT', 12, q) - env('PWAT', 3, q)), R(env('CAPE', 12, q) - env('CAPE', 3, q)), R(env('REFC', 12, q) - env('REFC', 3, q)),
                                 R(env('Td2', 12, q) - env('Td2', 3, q))])
    return {k: v.astype(np.float32) for k, v in L.items()}
regime = (np.digitize(np.nan_to_num(R(env('PWAT', 6, 0)), nan=0), [25.0, 40.0]) * 2 + (np.nan_to_num(R(env('CAPE', 6, 0)), nan=0) > 500)).astype(np.float32)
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
P = {}
for q, name in ((0, 'point'), (1, '9 km'), (2, '33 km'), (3, '93 km')):
    LP = {k: oof(np.column_stack([v, lc, elev, reg, sea]).astype(np.float32), y) for k, v in size_lines(q).items()}
    lg = np.column_stack([logit(p) for p in LP.values()])
    pc = oof(np.column_stack([lg, lc, regime, reg]).astype(np.float32), y)
    ps = sets_cascade(np.column_stack([lg, lc, regime]).astype(np.float32), y, pc)
    ps = sets_cascade(np.column_stack([lg, lc, reg * 4 + sea]).astype(np.float32), y, ps)
    P[q] = ps
    try: log(f'size {name}: lines', {k: round(roc_auc_score(y[te], p[te]), 3) for k, p in LP.items()}, 'stack AUC', round(roc_auc_score(y[te], ps[te]), 4))
    except Exception: log(f'size {name} done')
np.savez('rain_sizes_SMOKE.npz' if SMOKE else 'rain_sizes.npz', **{f'p{q}': P[q] for q in range(4)})
cx = np.column_stack([logit(P[q]) for q in range(4)] + [logit(P[0]) - logit(P[1]), logit(P[1]) - logit(P[2]), logit(P[2]) - logit(P[3]), lc])
def lfit(Fx, t, V):
    Fx = np.nan_to_num(np.asarray(Fx, np.float32)); mu, sd = Fx[V].mean(0), Fx[V].std(0) + 1e-6
    return LogisticRegression(C=0.5, max_iter=3000).fit((Fx[V] - mu) / sd, t[V]).predict_proba((Fx - mu) / sd)[:, 1].astype(np.float32)
mq = MQ[di, si]; mp = MP[di, si]
mos_raw = (mq[:, 0] >= 4).astype(np.float32)
mos_feat = np.column_stack([mq[:, 0], mp[:, 0], mos_raw])
ha = R(env('APCP', 12, 0)) - R(env('APCP', 6, 0)); hrrr_raw = (ha >= 12.7).astype(np.float32)
hrrr_feat = np.column_stack([np.log1p(np.maximum(np.nan_to_num(ha), 0)), hrrr_raw])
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
    Rw.append(scores(mos_raw, f'{per}: NOAA GFS MOS 18Z, raw (00-06Z category 0.50 in+)', Tm, binary=True))
    Rw.append(scores(p_mos, f'{per}: NOAA GFS MOS 18Z, rescaled', Tm))
    Rw.append(scores(hrrr_raw, f'{per}: NOAA HRRR 18Z 00-06Z rain, raw (0.50 in+)', Tm, binary=True))
    Rw.append(scores(p_hrrr, f'{per}: NOAA HRRR 18Z 00-06Z rain, rescaled', Tm))
    Rw.append(scores(P[0], f'{per}: Ours, station point only', Tm))
    Rw.append(scores(p_ours, f'{per}: Ours, multi-size Complexity', Tm))
    Rw.append(scores(p_both, f'{per}: NOAA MOS + ours', Tm))
df = pd.DataFrame(Rw); pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 70)
print('\n=== HEAVY RAIN RACE ==='); print(df.to_string(index=False)); df.to_csv('rain_rt_SMOKE.csv' if SMOKE else 'rain_rt.csv', index=False)
log('done')
