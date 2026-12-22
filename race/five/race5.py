# Heat / humidity / thunderstorm / cold / freezing-rain races vs NOAA (22 Dec 2026).
# Design: Michael Hugh Harrington (Complexity, Sets, cascades, multi-line). Patent Pending. Measured values only.
# Same standard and the same structure as the fog, heavy-rain and snow races: inputs out before NOAA's guidance; climatology
# from 2005-2014 station reports; frozen design; learn 2015-2016 (out-of-fold by year), settings / rescaling / thresholds
# 2017-2018, BLIND 2019-2024, FINAL 2025 once. 384 long-running ASOS stations; periods with fewer than 5 reports dropped.
#
#   heat     this afternoon (18-00 UTC): heat index of THR (100 F) or more at any report.               May-September
#   humid    this afternoon: dew point of THR (70 F) or more at any report.                            May-September
#   thunder  this afternoon: thunder reported (TS in present weather, at the station or in the vicinity) May-September
#            Ours: NOAA HRRR 12 UTC run (complete about 13:15 UTC). NOAA: GFS MOS 12 UTC (out about 16-17 UTC), HRRR 12 UTC.
#   cold     tonight (06-12 UTC): wind chill of THR (0 F) or lower at any report.                      October-April
#   ice      this evening (00-06 UTC): freezing rain or freezing drizzle reported.                     October-April
#            Ours: NOAA HRRR 18 UTC run (complete about 19:30 UTC), hours present in every year (through 09 UTC).
#            NOAA: GFS MOS 18 UTC (out about 22 UTC), HRRR 18 UTC (every hour it issued).
# Ours: data lines per size (station point, ~9, ~33, ~93 km), each its own model; one more line from the station's own
#   reports made before the run (yesterday afternoon, last evening, this morning up to 12 UTC; nothing later);
#   Sets (weather regime, region x season, station), each shrunk toward its parent by how much data it has seen;
#   multi-size Complexity cross-checks; climatology.  OBS=0 leaves the station-report line out (HRRR only).
# Usage: python3 race5.py heat|humid|thunder|cold|ice      (THR=..., TAG=... for a second threshold)
import numpy as np, pandas as pd, os, json, time, datetime as dtm, sys
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from wxcalc import heat_index, wind_chill
t0 = time.time()
def log(*a): print(*a, round(time.time() - t0), 's', flush=True)
def logit(p): p = np.clip(np.asarray(p, np.float32), 1e-6, 1 - 1e-6); return np.log(p / (1 - p)).astype(np.float32)
TARGET = sys.argv[1]
CONF = {'heat': ('pm', 100.0), 'humid': ('pm', 70.0), 'thunder': ('pm', None), 'cold': ('night', 0.0), 'ice': ('night', None)}[TARGET]
SET = CONF[0]; THR = float(os.environ.get('THR', CONF[1] if CONF[1] is not None else 0)); TAG = os.environ.get('TAG', TARGET)
DEBUG = bool(os.environ.get('DEBUG'))
ST = pd.read_csv('stations.csv'); NS = len(ST)
MONTHS = (5, 6, 7, 8, 9) if SET == 'pm' else (10, 11, 12, 1, 2, 3, 4)
days = []; d = dtm.date(2015, 1, 1)
while d <= dtm.date(2025, 12, 31):
    if d.month in MONTHS: days.append(d)
    d += dtm.timedelta(days=1)
D = len(days)
# ---------- truth and climatology from the station reports ----------
TR = np.load('truth.npz'); T0 = dtm.date(2005, 1, 1)
def truth(a):
    if TARGET == 'heat': return a['n_pm_t'] >= 5, a['himax'] >= THR
    if TARGET == 'humid': return a['n_pm_t'] >= 5, a['tdmax'] >= THR
    if TARGET == 'thunder': return a['n_pm'] >= 5, a['ts'] > 0
    if TARGET == 'cold': return a['n_ng'] >= 5, a['wcmin'] <= THR
    if TARGET == 'ice': return a['n_ev'] >= 5, a['fz'] > 0
ti = np.array([(x - T0).days for x in days]); TA = {k: TR[k] for k in TR.files}; A = {k: TA[k][ti] for k in TA}
with np.errstate(invalid='ignore'): truth_ok, Y = truth(A)
Y = Y & truth_ok
cdays = [T0 + dtm.timedelta(days=k) for k in range((dtm.date(2014, 12, 31) - T0).days + 1)]
ci = np.array([k for k, x in enumerate(cdays) if x.month in MONTHS]); cm = np.array([cdays[k].month for k in ci])
with np.errstate(invalid='ignore'): cok, cy = truth({k: TA[k][ci] for k in TA})
num = np.zeros((13, NS)); den = np.zeros((13, NS))
for m in MONTHS: num[m] = (cy & cok)[cm == m].sum(0); den[m] = cok[cm == m].sum(0)
allm = num.sum(1) / np.maximum(den.sum(1), 1); CLIM = (num + 20 * allm[:, None]) / (den + 20)
log(TAG, 'station-periods with truth', int(truth_ok.sum()), 'events', int(Y.sum()), '| climatology periods 2005-2014', int(den.sum()))
# ---------- NOAA HRRR at the stations ----------
LAY = [tuple(x) for x in json.load(open(f'hrrr_{SET}_layout.json'))]; COL = {hn: 4 * k for k, hn in enumerate(LAY)}; NCOL = 4 * len(LAY)
H = np.full((D, NS, NCOL), np.nan, np.float32)
for i, x in enumerate(days):
    f = f'hrrr_{SET}/{x:%Y%m%d}.npy'
    if os.path.exists(f): H[i] = np.load(f)
hr_ok = ~np.isnan(H[:, :, COL[(12, 'T2')]]).all(1) & ~np.isnan(H[:, :, COL[(6, 'T2')]]).all(1)
# ---------- NOAA GFS MOS ----------
MS = np.load(f'mos_{SET}.npz'); mi = np.array([(x - dtm.date(2015, 1, 1)).days for x in days])
M = {k: (MS[k][:, mi] if MS[k].ndim == 3 else MS[k][mi]) for k in MS.files}
mos_ok = np.isfinite(M['tmp'][2]) & (np.isfinite(M['t06']) if TARGET == 'thunder' else True) & ((np.isfinite(M['p06']) & np.isfinite(M['poz'][2])) if TARGET == 'ice' else True)
log('MOS station-periods', int(mos_ok.sum()), '| HRRR days', int(hr_ok.sum()), 'of', D)
di, si = np.nonzero(truth_ok & hr_ok[:, None]); N = len(di)
yr = np.array([x.year for x in days])[di]; mon = np.array([x.month for x in days])[di]; y = Y[di, si]; ok = mos_ok[di, si]
if DEBUG: yr = 2015 + (di * 7 + si) % 11                                          # code test only: spreads the days over all years
tr = (yr >= 2015) & (yr <= 2016); va = (yr >= 2017) & (yr <= 2018) & ok; te = (yr >= 2019) & (yr <= 2024) & ok; fin = (yr == 2025) & ok
clim = CLIM[mon, si].astype(np.float32); lc = np.log(clim + 1e-4).astype(np.float32)
lat = ST.lat.values[si]; lon = ST.lon.values[si]; elev = ST.elev.values[si].astype(np.float32)
reg = (np.digitize(lat, [33, 40]) * 4 + np.digitize(lon, [-110, -97, -85])).astype(np.float32)
sea = (mon - 5 if SET == 'pm' else np.digitize(mon, [2, 4, 10, 12])).astype(np.float32)
log('rows', N, 'learn', int(tr.sum()), 'choose', int(va.sum()), 'blind', int(te.sum()), 'final', int(fin.sum()), 'event rate', round(float(y.mean()), 4))
def E(n, h, q): return H[di, si, COL[(h, n)] + q]
def Mr(a): return a[di, si]
def KF(k): return (k - 273.15) * 1.8 + 32
def lp(x): return np.log1p(np.maximum(x, 0))
def nmax(*a): return np.nanmax(np.column_stack(a), 1)
def nmin(*a): return np.nanmin(np.column_stack(a), 1)
import warnings; warnings.filterwarnings('ignore')
# ---------- data lines (each becomes its own model at each size) ----------
if SET == 'pm':
    HRS = range(6, 13)
    def size_lines(q):
        T = {h: KF(E('T2', h, q)) for h in (3, *HRS)}; Td = {h: KF(E('Td2', h, q)) for h in (3, *HRS)}; HI = {h: heat_index(T[h], Td[h]) for h in HRS}
        L = {}
        L['temperature'] = [T[3], T[6], T[9], T[12], nmax(*[T[h] for h in HRS]), KF(E('T850', 6, q)), KF(E('T850', 12, q))]
        L['moisture'] = [Td[3], Td[6], Td[9], Td[12], nmax(*[Td[h] for h in HRS]), E('PWAT', 6, q), E('PWAT', 12, q), E('MSTAV', 6, q), E('MSTAV', 12, q)]
        L['heat index'] = [HI[h] for h in HRS] + [nmax(*[HI[h] for h in HRS])]
        L['wind/mixing'] = [E(n, h, q) for n in ('WSPD', 'GUST', 'HPBL') for h in (6, 9, 12)]
        L['cloud/sun'] = [E('TCDC', h, q) for h in (3, 6, 9, 12)] + [E('DSWRF', 6, q), E('DSWRF', 9, q)]
        L['storms'] = ([E('CAPE', h, q) for h in (3, 6, 9, 12)] + [E('CIN', h, q) for h in (6, 9, 12)] + [E('REFC', h, q) for h in HRS]
                       + [nmax(*[E('REFC', h, q) for h in HRS]), lp(E('APCP', 12, q)), lp(E('APCP', 12, q) - E('APCP', 6, q))])
        L['flows'] = [T[9] - T[3], Td[9] - Td[3], E('TCDC', 9, q) - E('TCDC', 3, q), E('PWAT', 12, q) - E('PWAT', 6, q), E('CAPE', 9, q) - E('CAPE', 3, q),
                      E('U10', 9, q), E('V10', 9, q), E('U10', 12, q), E('V10', 12, q)]
        return {k: np.column_stack(v).astype(np.float32) for k, v in L.items()}
    t9 = np.nan_to_num(KF(E('T2', 9, 0)), nan=80.0); d9 = np.nan_to_num(KF(E('Td2', 9, 0)), nan=55.0)
    if TARGET == 'thunder': regime = np.digitize(np.nan_to_num(E('CAPE', 9, 0)), [250, 1500]) * 3 + np.digitize(np.nan_to_num(E('PWAT', 9, 0), nan=25.0), [20, 35])
    else: regime = np.digitize(t9, [80, 90]) * 3 + np.digitize(d9, [55, 65])
else:
    HRS = (6, 9, 12, 15)
    def size_lines(q):
        T = {h: KF(E('T2', h, q)) for h in HRS}; W = {h: E('WSPD', h, q) * 2.23694 for h in HRS}; WC = {h: wind_chill(T[h], W[h]) for h in HRS}
        Td = {h: KF(E('Td2', h, q)) for h in HRS}; L = {}
        L['temperature'] = [T[h] for h in HRS] + [nmin(*[T[h] for h in HRS]), KF(E('TSFC', 12, q)), KF(E('TSFC', 15, q))]
        L['wind'] = [W[h] for h in HRS] + [E('GUST', h, q) for h in HRS]
        L['wind chill'] = [WC[h] for h in HRS] + [nmin(*[WC[h] for h in (9, 12, 15)])]
        L['elevation temps'] = ([KF(E(n, h, q)) for n in ('T925', 'T850', 'T700') for h in (6, 12)]
                                + [KF(E('T850', h, q)) - T[h] for h in (9, 12)] + [KF(E('T925', h, q)) - T[h] for h in (9, 12)])
        L['precipitation'] = ([lp(E('APCP', h, q)) for h in HRS] + [lp(E('APCP', 12, q) - E('APCP', 6, q)), lp(E('APCP', 15, q) - E('APCP', 9, q))]
                              + [E('REFC', h, q) for h in HRS])
        L['precipitation type'] = [E(n, h, q) for n in ('CFRZR', 'CSNOW', 'CICEP', 'CPOFP') for h in HRS]
        L['moisture/cloud'] = [Td[h] for h in HRS] + [T[h] - Td[h] for h in (6, 12)] + [E('TCDC', h, q) for h in HRS]
        L['ground'] = [lp(E('SNOD', 6, q) * 100), lp(E('SNOD', 15, q) * 100), KF(E('TSFC', 9, q)) - T[9], KF(E('TSFC', 9, q))]
        L['flows'] = [T[15] - T[6], W[15] - W[6], E('TCDC', 15, q) - E('TCDC', 6, q), KF(E('T850', 12, q)) - KF(E('T850', 6, q)),
                      E('U10', 12, q), E('V10', 12, q)]
        return {k: np.column_stack(v).astype(np.float32) for k, v in L.items()}
    if TARGET == 'cold':
        regime = np.digitize(np.nan_to_num(KF(E('T2', 12, 0)), nan=30.0), [10, 25]) * 3 + np.digitize(np.nan_to_num(E('WSPD', 12, 0) * 2.23694, nan=7.0), [5, 12])
    else:
        regime = (np.digitize(np.nan_to_num(KF(E('T2', 9, 0)), nan=40.0), [28, 33, 36]) * 2
                  + (np.nan_to_num(E('APCP', 12, 0) - E('APCP', 6, 0)) > 0.25))
regime = regime.astype(np.float32)
# station-report line: the station's own reports before the run. Rows dated d-1 are yesterday afternoon (18-00 UTC),
# last evening (00-06 UTC today) and this morning (06-12 UTC today); all are in before the 12 UTC and 18 UTC runs finish.
def B(name, back): return TA[name][ti[di] - back, si]
if SET == 'pm': OBSL = [B('himax', 1), B('tmax', 1), B('tdmax', 1), B('ts', 1), B('tmin', 1), B('himax', 2), B('tdmax', 2), B('tmin', 2)]
else: OBSL = [B('tmin', 1), B('wcmin', 1), B('tmin', 2), B('wcmin', 2), B('tmax', 1), B('tdmax', 1), B('fz', 1), B('ts', 1)]
OBSL = np.column_stack(OBSL).astype(np.float32); USE_OBS = os.environ.get('OBS', '1') != '0'
def hgb(Xa, t, sel):
    return HistGradientBoostingClassifier(max_iter=int(os.environ.get("MAXIT", 250)), learning_rate=0.05, max_leaf_nodes=24, min_samples_leaf=200, l2_regularization=2.0,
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
            if npos < 30 or r_.sum() == 0 or npos == trm.sum(): continue
            mu, sd = Z[trm, :-1].mean(0), Z[trm, :-1].std(0) + 1e-6
            lr = LogisticRegression(C=0.5, max_iter=3000).fit((Z[trm, :-1] - mu) / sd, t[trm]); a = npos / (npos + 200.0)
            out[r_] = a * lr.predict_proba((Z[r_, :-1] - mu) / sd)[:, 1] + (1 - a) * base[r_]
    return out
P = {}; PS = {}
if os.environ.get('RESUME') and os.path.exists(f'{TAG}_sizes.npz'):
    Z_ = np.load(f'{TAG}_sizes.npz'); assert len(Z_['p0']) == N; P = {q: Z_[f'p{q}'] for q in range(4)}; PS = {q: Z_[f's{q}'] for q in range(4)}
    log('size forecasts loaded from the finished run (nothing refitted)')
LPO = oof(np.column_stack([OBSL, lc, elev, reg, sea]).astype(np.float32), y) if (USE_OBS and not P) else None
for q, name in ((0, 'point'), (1, '9 km'), (2, '33 km'), (3, '93 km')):
    if q in P: continue
    LP = {k: oof(np.column_stack([v, lc, elev, reg, sea]).astype(np.float32), y) for k, v in size_lines(q).items()}
    if USE_OBS: LP['station reports'] = LPO
    lg = np.column_stack([logit(p) for p in LP.values()])
    pc = oof(np.column_stack([lg, lc, regime, reg]).astype(np.float32), y)
    ps = sets_cascade(np.column_stack([lg, lc, regime]).astype(np.float32), y, pc)
    ps = sets_cascade(np.column_stack([lg, lc, reg * 5 + sea]).astype(np.float32), y, ps)
    P[q] = ps; PS[q] = sets_cascade(np.column_stack([lg, lc, si]).astype(np.float32), y, ps)
    try: log(f'size {name}: lines', {k: round(roc_auc_score(y[te], p[te]), 3) for k, p in LP.items()}, 'stack AUC', round(roc_auc_score(y[te], ps[te]), 4), 'with station Sets', round(roc_auc_score(y[te], PS[q][te]), 4))
    except Exception: log(f'size {name} done')
if not os.environ.get('RESUME'): np.savez(f'{TAG}_sizes.npz', **{f'p{q}': P[q] for q in range(4)}, **{f's{q}': PS[q] for q in range(4)})
cx = np.column_stack([logit(P[q]) for q in range(4)] + [logit(PS[q]) for q in range(4)] + [logit(P[0]) - logit(P[1]), logit(P[1]) - logit(P[2]), logit(P[2]) - logit(P[3]), lc])
def lfit(Fx, t, V):
    Fx = np.nan_to_num(np.asarray(Fx, np.float32)); mu, sd = Fx[V].mean(0), Fx[V].std(0) + 1e-6
    return LogisticRegression(C=0.5, max_iter=3000).fit((Fx[V] - mu) / sd, t[V]).predict_proba((Fx - mu) / sd)[:, 1].astype(np.float32)
# ---------- NOAA's forecasts of the same event: raw as issued, and rescaled on 2017-2018 ----------
mos_prob = False
if TARGET in ('heat', 'humid'):
    mt = np.column_stack([Mr(M['tmp'][a]) for a in range(3)]); md = np.column_stack([Mr(M['dpt'][a]) for a in range(3)]); nx = Mr(M['nx'])
    tmx = np.nanmax(mt, 1); tmx2 = np.where(np.isfinite(nx), np.maximum(nx, tmx), tmx); dmx = np.nanmax(md, 1); dmn = np.nanmean(md, 1)
    hT = np.column_stack([KF(E('T2', h, 0)) for h in HRS]); hD = np.column_stack([KF(E('Td2', h, 0)) for h in HRS])
    if TARGET == 'heat':
        mhi = np.fmax(np.nanmax(heat_index(mt, md), 1), heat_index(tmx2, dmn)); mos_raw = (mhi >= THR).astype(np.float32)
        mos_feat = np.column_stack([mhi, tmx2, dmx, dmn, mos_raw]); MOSN = 'NOAA GFS MOS 12Z heat index (from its temperature and dew point)'
        hhi = np.nanmax(heat_index(hT, hD), 1); hrrr_raw = (hhi >= THR).astype(np.float32); hrrr_feat = np.column_stack([hhi, np.nanmax(hT, 1), hrrr_raw])
        HRN = 'NOAA HRRR 12Z heat index at the station'
    else:
        mos_raw = (dmx >= THR).astype(np.float32); mos_feat = np.column_stack([dmx, dmn, tmx2, mos_raw]); MOSN = 'NOAA GFS MOS 12Z dew point'
        hdx = np.nanmax(hD, 1); hrrr_raw = (hdx >= THR).astype(np.float32); hrrr_feat = np.column_stack([hdx, np.nanmean(hD, 1), hrrr_raw])
        HRN = 'NOAA HRRR 12Z dew point at the station'
elif TARGET == 'thunder':
    t6 = Mr(M['t06']); mos_raw = np.nan_to_num(t6 / 100.0).astype(np.float32); mos_prob = True
    mos_feat = np.column_stack([t6, np.nan_to_num(Mr(M['t06s'])), np.nan_to_num(Mr(M['p06']))]); MOSN = 'NOAA GFS MOS 12Z thunderstorm chance'
    r0 = nmax(*[E('REFC', h, 0) for h in HRS]); r2 = nmax(*[E('REFC', h, 2) for h in HRS])
    hrrr_raw = (r2 >= 40).astype(np.float32); hrrr_feat = np.column_stack([r0, r2, hrrr_raw]); HRN = 'NOAA HRRR 12Z storms (40 dBZ within ~16 km)'
elif TARGET == 'cold':
    mt = np.column_stack([Mr(M['tmp'][a]) for a in (2, 3, 4)]); mw = np.column_stack([Mr(M['wsp'][a]) for a in (2, 3, 4)]) * 1.15078; nx = Mr(M['nx'])
    tmn = np.nanmin(mt, 1); tmn2 = np.where(np.isfinite(nx), np.minimum(nx, tmn), tmn); wmx = np.nanmax(mw, 1)
    mwc = np.fmin(np.nanmin(wind_chill(mt, mw), 1), wind_chill(tmn2, wmx)); mos_raw = (mwc <= THR).astype(np.float32)
    mos_feat = np.column_stack([mwc, tmn2, wmx, mos_raw]); MOSN = 'NOAA GFS MOS 18Z wind chill (from its temperature and wind)'
    HH = range(12, 19); hT = np.column_stack([KF(E('T2', h, 0)) for h in HH]); hW = np.column_stack([E('WSPD', h, 0) for h in HH]) * 2.23694
    hwc = np.nanmin(wind_chill(hT, hW), 1); hrrr_raw = (hwc <= THR).astype(np.float32); hrrr_feat = np.column_stack([hwc, np.nanmin(hT, 1), hrrr_raw])
    HRN = 'NOAA HRRR 18Z wind chill at the station'
else:
    q6 = np.nan_to_num(Mr(M['q06'])); p6 = np.nan_to_num(Mr(M['p06'])); pz = np.nanmean(np.column_stack([Mr(M['poz'][a]) for a in range(3)]), 1)
    psn = np.nanmean(np.column_stack([Mr(M['pos'][a]) for a in range(3)]), 1); iz = np.nan_to_num(np.nanmax(np.column_stack([Mr(M['isz'][a]) for a in range(3)]), 1))
    mos_raw = ((q6 >= 1) & (iz > 0)).astype(np.float32); mt9 = Mr(M['tmp'][1])
    mos_feat = np.column_stack([q6, p6, pz, psn, iz, mt9, p6 * np.nan_to_num(pz) / 100.0, mos_raw]); MOSN = 'NOAA GFS MOS 18Z freezing precipitation'
    fz = np.column_stack([E('CFRZR', h, 0) for h in range(6, 13)]); fzs = np.nansum(fz, 1)
    hrrr_raw = (fzs > 0).astype(np.float32); hrrr_feat = np.column_stack([fzs, hrrr_raw]); HRN = 'NOAA HRRR 18Z freezing rain at the station'
p_mos = lfit(mos_feat, y, va); p_hrrr = lfit(hrrr_feat, y, va); p_ours = lfit(cx, y, va); p_both = lfit(np.column_stack([mos_feat, cx]), y, va)
def _csi(w, yt):
    h = (w & yt).sum(); return h / max(h + (w & ~yt).sum() + (~w & yt).sum(), 1)
def scores(p, name, Tm, binary=False):
    yt = y[Tm]; brier = np.mean((p[Tm] - yt) ** 2); bc = np.mean((clim[Tm] - yt) ** 2)
    if binary: th = 0.5
    else:
        cand = np.unique(np.quantile(p[va], np.linspace(0.2, 0.9999, 800))); th = max(cand, key=lambda t: _csi(p[va] >= t, y[va]))
    w = p[Tm] >= th; hits = (w & yt).sum(); fa = (w & ~yt).sum(); miss = (~w & yt).sum()
    return dict(method=name, AUC=round(roc_auc_score(yt, p[Tm]), 4), Brier_skill_vs_climatology=round(1 - brier / bc, 4),
                CSI=round(hits / max(hits + fa + miss, 1), 4), hit_rate=round(hits / max(hits + miss, 1), 4),
                false_alarm_ratio=round(fa / max(hits + fa, 1), 4), hits=int(hits), false_alarms=int(fa), misses=int(miss))
Rw = []
for per, Tm in (('BLIND 2019-2024', te), ('FINAL 2025', fin)):
    Rw.append(scores(clim, f'{per}: Climatology (station x month)', Tm))
    Rw.append(scores(mos_raw, f'{per}: {MOSN}, raw', Tm, binary=not mos_prob))
    Rw.append(scores(p_mos, f'{per}: {MOSN}, rescaled', Tm))
    Rw.append(scores(hrrr_raw, f'{per}: {HRN}, raw', Tm, binary=True))
    Rw.append(scores(p_hrrr, f'{per}: {HRN}, rescaled', Tm))
    Rw.append(scores(P[0], f'{per}: Ours, station point only', Tm))
    Rw.append(scores(p_ours, f'{per}: Ours, multi-size Complexity', Tm))
    Rw.append(scores(p_both, f'{per}: NOAA MOS + ours', Tm))
df = pd.DataFrame(Rw); pd.set_option('display.width', 260); pd.set_option('display.max_colwidth', 90)
print(f'\n=== {TAG.upper()} RACE (threshold {THR}) ==='); print(df.to_string(index=False))
if not DEBUG: df.to_csv(f'{TAG}_rt.csv', index=False)
# ---------- fewer false alarms: a stricter yes/no cut-off ----------
# FAR_TARGETS=0.10,0.05 : for each target, every forecast gets the lowest cut-off whose false-alarm ratio on the settings
# years 2017-2018 is at or below the target (so it keeps as many hits as that false-alarm level allows). The cut-off is then
# used unchanged on the blind years and on 2025. NOAA's raw yes/no forecasts have no cut-off and are listed as issued.
FT = [float(x) for x in os.environ.get('FAR_TARGETS', '').split(',') if x]
if FT:
    def far_cut(p, target):
        cand = np.unique(np.quantile(p[va], np.linspace(0.2, 0.99995, 1500)))
        for t in cand:
            w = p[va] >= t; h = (w & y[va]).sum(); fa = (w & ~y[va]).sum()
            if h + fa > 0 and fa / (h + fa) <= target: return float(t)
        return float(cand[-1])
    def row(name, w, Tm, rule, th=np.nan):
        yt = y[Tm]; w = w[Tm]; hits = (w & yt).sum(); fa = (w & ~yt).sum(); miss = (~w & yt).sum()
        return dict(method=name, cut_off_rule=rule, cut_off=round(th, 4), false_alarm_ratio=round(fa / max(hits + fa, 1), 4), hit_rate=round(hits / max(hits + miss, 1), 4),
                    CSI=round(hits / max(hits + fa + miss, 1), 4), hits=int(hits), false_alarms=int(fa), misses=int(miss))
    Lw = []
    for per, Tm in (('BLIND 2019-2024', te), ('FINAL 2025', fin)):
        if not mos_prob: Lw.append(row(f'{per}: {MOSN}, raw', mos_raw >= 0.5, Tm, 'as issued'))
        Lw.append(row(f'{per}: {HRN}, raw', hrrr_raw >= 0.5, Tm, 'as issued'))
        for tg in FT:
            for nm, p in ((f'{MOSN}, rescaled', p_mos), (f'{HRN}, rescaled', p_hrrr), ('Ours, multi-size Complexity', p_ours), ('NOAA MOS + ours', p_both)):
                th = far_cut(p, tg); Lw.append(row(f'{per}: {nm}', p >= th, Tm, f'false-alarm ratio {tg:.2f} or lower on 2017-2018', th))
    # like for like: ours at the same false-alarm ratio as each of NOAA's raw forecasts, matched inside the same period
    # (a comparison of the two forecasts at one false-alarm level; not a cut-off that could have been set in advance)
    def match_cut(p, Tm, target):
        cand = np.unique(np.quantile(p[Tm], np.linspace(0.2, 0.99995, 3000)))
        for t in cand:
            w = p[Tm] >= t; h = (w & y[Tm]).sum(); fa = (w & ~y[Tm]).sum()
            if h + fa > 0 and fa / (h + fa) <= target: return float(t)
        return float(cand[-1])
    for per, Tm in (('BLIND 2019-2024', te), ('FINAL 2025', fin)):
        for nm, raw in ((MOSN, mos_raw), (HRN, hrrr_raw)):
            if nm == MOSN and mos_prob: continue
            w = raw[Tm] >= 0.5; yt = y[Tm]; far = (w & ~yt).sum() / max(w.sum(), 1); th = match_cut(p_ours, Tm, far)
            Lw.append(row(f'{per}: Ours, multi-size Complexity', p_ours >= th, Tm, f'matched to the false-alarm ratio of {nm}, raw ({far:.4f})', th))
    dl = pd.DataFrame(Lw); print(f'\n=== {TAG.upper()}: FEWER FALSE ALARMS ==='); print(dl.to_string(index=False))
    if not DEBUG: dl.to_csv(f'{TAG}_lowfa.csv', index=False)
log('done')
