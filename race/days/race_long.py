# FOUR AND FIVE DAYS AHEAD. Michael Hugh Harrington (Sets, Cascades, Multi-Line, multi-size Complexity). Patent Pending. Measured values only.
# Pass 1: the day-3 method unchanged. Rules: RULES-DAYS-4-5-2026-12-22.txt. Input: one GFS 18 UTC run (gfs_long.py), no NOAA guidance.
# Saves saved/<target>_d<lead>.npz: per evening and station the event, climatology, NOAA's forecasts and our four size forecasts
# (out of fold in the learn years). Usage: python3 race_long.py rain|snow|cold|heat|humid 4|5
import sys, os, glob, time, datetime as dtm, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from wxcalc import heat_index, wind_chill
TG, LEAD = sys.argv[1], int(sys.argv[2]); t0 = time.time()
def log(*a): print(*a, round(time.time() - t0), 's', flush=True)
def logit(p): p = np.clip(np.asarray(p, np.float32), 1e-6, 1 - 1e-6); return np.log(p / (1 - p)).astype(np.float32)
def lp(x): return np.log1p(np.maximum(x, 0))
def KF(k): return (k - 273.15) * 1.8 + 32
ST = pd.read_csv('stations.csv'); NS = len(ST); sidx = {s: i for i, s in enumerate(ST.sid)}; T0 = dtm.date(2005, 1, 1)
MONTHS = {'rain': range(1, 13), 'snow': (10, 11, 12, 1, 2, 3, 4), 'cold': (10, 11, 12, 1, 2, 3, 4), 'heat': (5, 6, 7, 8, 9), 'humid': (5, 6, 7, 8, 9)}[TG]
B = LEAD - 1; days = []; d = dtm.date(2015, 1, 15) + dtm.timedelta(days=B)                 # days: the date D of the evening; run date R = D - B
while d <= dtm.date(2025, 12, 31):
    if d.month in MONTHS: days.append(d)
    d += dtm.timedelta(days=1)
D = len(days); dmap = {x: i for i, x in enumerate(days)}; ti = np.array([(x - T0).days for x in days])
# ---------- truth and climatology (2005-2014) ----------
if TG in ('rain', 'snow'):
    z = np.load('truth_ev.npz'); RS, SN = z['RS'], z['SN']; OK_ = ~np.isnan(RS); Y_ = (RS >= 0.5) if TG == 'rain' else ((RS >= 0.10) & SN)
else:
    z = np.load('../wx5/truth.npz'); TA = {k: z[k] for k in z.files}
    OK_, Y_ = (TA['n_ng'] >= 5, TA['wcmin'] <= 0) if TG == 'cold' else (TA['n_pm_t'] >= 5, (TA['himax'] >= 100) if TG == 'heat' else (TA['tdmax'] >= 70))
Y_ = Y_ & OK_; cd = [T0 + dtm.timedelta(days=k) for k in range((dtm.date(2014, 12, 31) - T0).days + 1)]; cm = np.array([x.month for x in cd]); num = np.zeros((13, NS)); den = np.zeros((13, NS))
for m in MONTHS: k = np.nonzero(cm == m)[0]; num[m] = Y_[k].sum(0); den[m] = OK_[k].sum(0)
allm = num.sum(1) / np.maximum(den.sum(1), 1); CLIM = (num + 20 * allm[:, None]) / (den + 20); truth_ok, Y = OK_[ti], Y_[ti]
# ---------- GFS ----------
FN = {'rain': ['APCP', 'PWAT', 'CAPE', 'CONV', 'DPT', 'U', 'V'], 'snow': ['APCP', 'SNOWW', 'CSNOW', 'CFRZR', 'CPOFP', 'T2', 'T925', 'T850', 'T700', 'DPT', 'CONV', 'SNOD'], 'temp': ['T2', 'DPT', 'U', 'V']}
def load(kind, nh):
    H = np.full((D, NS, len(FN[kind]) * nh * 4), np.nan, np.float32)
    for i, x in enumerate(days):
        f = f'd{LEAD}/{kind}/{x - dtm.timedelta(days=B):%Y%m%d}.npy'
        if os.path.exists(f): H[i] = np.load(f)
    return H
HX = {k: load(k, 4 if k != 'temp' else 3) for k in ({'rain': ('rain',), 'snow': ('snow',), 'cold': ('temp', 'snow'), 'heat': ('temp', 'rain'), 'humid': ('temp', 'rain')}[TG])}
KEYF = [HX[k][:, :, 0] for k in HX]; hr_ok = np.all([~np.isnan(a).all(1) for a in KEYF], 0) & np.all([~np.isnan(HX[k][:, :, -4]).all(1) for k in HX], 0)
di, si = np.nonzero(truth_ok & hr_ok[:, None]); N = len(di)
yr = np.array([x.year for x in days])[di]; mon = np.array([x.month for x in days])[di]; y = Y[di, si]
tr = yr <= 2020; yf = 2015 + (yr - 2015) // 2 * 2; clim = CLIM[mon, si].astype(np.float32); lc = np.log(clim + 1e-4).astype(np.float32)
lat, lon = ST.lat.values[si], ST.lon.values[si]; elev = ST.elev.values[si].astype(np.float32); reg = (np.digitize(lat, [33, 40]) * 4 + np.digitize(lon, [-110, -97, -85])).astype(np.float32)
sea = {'rain': np.digitize(mon, [3, 6, 9, 12]) % 4, 'snow': np.digitize(mon, [2, 4, 10, 12]), 'cold': np.digitize(mon, [2, 4, 10, 12]), 'heat': mon - 5, 'humid': mon - 5}[TG].astype(np.float32)
def V(kind, f, h, q): return HX[kind][di, si, (h * len(FN[kind]) + FN[kind].index(f)) * 4 + q]        # h = 0.. the hour's place
log(TG, 'day', LEAD, 'rows', N, 'learn', int(tr.sum()), 'events', int(y.sum()), 'GFS days', int(hr_ok.sum()), 'of', D)
c_ = np.column_stack
def size_lines(q):
    if TG == 'rain':
        r = lambda f, h: V('rain', f, h, q); L = {
        'rain': c_([lp(r('APCP', h)) for h in range(4)] + [lp(r('APCP', 3) - r('APCP', 1)), lp(r('APCP', 2) - r('APCP', 1)), lp(r('APCP', 3) - r('APCP', 2))]),
        'moisture': c_([r('PWAT', h) for h in range(4)] + [r('DPT', h) for h in range(4)]), 'instability': c_([lp(r('CAPE', h)) for h in range(4)]), 'storms': c_([r('CONV', h) for h in range(4)]),
        'wind': c_([r('U', h) for h in range(4)] + [r('V', h) for h in range(4)]), 'flow': c_([r(f, 3) - r(f, 0) for f in ('PWAT', 'CAPE', 'CONV', 'DPT')])}
    elif TG == 'snow':
        r = lambda f, h: V('snow', f, h, q); L = {
        'precip': c_([lp(r('APCP', h)) for h in range(4)] + [lp(r('APCP', 3) - r('APCP', 1))]),
        'snow': c_([lp(r('SNOWW', h)) for h in range(4)] + [lp(r('SNOWW', 3) - r('SNOWW', 1))] + [r('CSNOW', h) for h in range(4)] + [r('CPOFP', h) for h in range(4)]),
        'elevation temps': c_([r(f, h) for f in ('T2', 'T925', 'T850', 'T700') for h in (1, 3)] + [r('T850', 2) - r('T2', 2), r('T925', 2) - r('T2', 2)]), 'ice': c_([r('CFRZR', h) for h in range(4)]),
        'moisture/storms': c_([r('DPT', h) for h in range(4)] + [r('CONV', h) for h in range(4)]), 'ground': c_([lp(r('SNOD', h) * 100) for h in (0, 3)]), 'flow': c_([r(f, 3) - r(f, 0) for f in ('T2', 'T850', 'CONV', 'CPOFP')])}
    else:
        T = [KF(V('temp', 'T2', h, q)) for h in range(3)]; Td = [KF(V('temp', 'DPT', h, q)) for h in range(3)]; U = [V('temp', 'U', h, q) for h in range(3)]; W_ = [V('temp', 'V', h, q) for h in range(3)]
        W = [np.hypot(a, b) * 2.23694 for a, b in zip(U, W_)]
        if TG == 'cold':
            r = lambda f, h: V('snow', f, h, q); E2 = KF(r('T2', 3)); WC = [wind_chill(a, b) for a, b in zip(T, W)]; L = {
            'temperature': c_(T + [E2, np.nanmin(c_(T), 1)]), 'wind': c_(W), 'wind chill': c_(WC + [np.nanmin(c_(WC), 1)]), 'elevation temps': c_([KF(r(f, h)) for f in ('T925', 'T850', 'T700') for h in (1, 3)] + [KF(r('T850', 3)) - E2, KF(r('T925', 3)) - E2]),
            'moisture': c_(Td + [a - b for a, b in zip(T, Td)]), 'ground': c_([lp(r('SNOD', h) * 100) for h in (0, 3)] + [lp(r('SNOWW', 3))]), 'flow': c_([T[2] - T[0], W[2] - W[0], T[0] - KF(r('T2', 0)), KF(r('T850', 3)) - KF(r('T850', 0)), U[1], W_[1]])}
        else:
            r = lambda f, h: V('rain', f, h, q); HI = [heat_index(a, b) for a, b in zip(T, Td)]; L = {
            'temperature': c_(T + [np.nanmax(c_(T), 1)]), 'moisture': c_(Td + [np.nanmax(c_(Td), 1), r('PWAT', 0), r('PWAT', 1)]), 'heat index': c_(HI + [np.nanmax(c_(HI), 1)]), 'wind': c_(W + U + W_),
            'storms': c_([lp(r('CAPE', h)) for h in (0, 1)] + [lp(r('APCP', 1)), r('CONV', 0), r('CONV', 1)]), 'flow': c_([T[2] - T[0], Td[2] - Td[0], r('PWAT', 1) - r('PWAT', 0)])}
    return {k: v.astype(np.float32) for k, v in L.items()}
if TG == 'rain': regime = np.digitize(np.nan_to_num(V('rain', 'PWAT', 1, 0)), [25.0, 40.0]) * 2 + (np.nan_to_num(V('rain', 'CAPE', 1, 0)) > 500)
elif TG == 'snow': regime = np.digitize(np.nan_to_num(V('snow', 'T2', 2, 0), nan=280.0), [271.15, 275.15]) * 2 + (np.nan_to_num(V('snow', 'APCP', 3, 0) - V('snow', 'APCP', 1, 0)) > 1.0)
elif TG == 'cold': regime = np.digitize(np.nan_to_num(KF(V('temp', 'T2', 1, 0)), nan=30.0), [10, 25]) * 3 + np.digitize(np.nan_to_num(np.hypot(V('temp', 'U', 1, 0), V('temp', 'V', 1, 0)) * 2.23694, nan=7.0), [5, 12])
else: regime = np.digitize(np.nan_to_num(KF(V('temp', 'T2', 1, 0)), nan=80.0), [80, 90]) * 3 + np.digitize(np.nan_to_num(KF(V('temp', 'DPT', 1, 0)), nan=55.0), [55, 65])
regime = regime.astype(np.float32)
def hgb(Xa, t, sel):
    return HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_leaf_nodes=24, min_samples_leaf=200, l2_regularization=2.0, categorical_features=[Xa.shape[1] - 2, Xa.shape[1] - 1], early_stopping=False, random_state=0).fit(Xa[sel], t[sel])
REC = {'oof': [], 'sets': []}                   # the models fitted on all learn years: the ones that forecast new days
def oof(Xa, t):
    p = np.zeros(len(t), np.float32)
    for yv in (2015, 2017, 2019): r_ = tr & (yf == yv); p[r_] = hgb(Xa, t, tr & (yf != yv)).predict_proba(Xa[r_])[:, 1]
    r_ = ~tr; m = hgb(Xa, t, tr); REC['oof'].append(m); p[r_] = m.predict_proba(Xa[r_])[:, 1]; return p
def sets_cascade(Z, t, base):
    out = base.copy(); rec = {}; REC['sets'].append(rec)
    for g in np.unique(Z[:, -1]):
        m = Z[:, -1] == g
        for yv in (2015, 2017, 2019, None):
            trm = tr & m & ((yf != yv) if yv else True); r_ = (m & tr & (yf == yv)) if yv else (m & ~tr); npos = t[trm].sum()
            if npos < 30 or r_.sum() == 0 or npos == trm.sum(): continue
            mu, sd = Z[trm, :-1].mean(0), Z[trm, :-1].std(0) + 1e-6; lr = LogisticRegression(C=0.5, max_iter=3000).fit((Z[trm, :-1] - mu) / sd, t[trm]); a = npos / (npos + 200.0)
            if yv is None: rec[float(g)] = (mu, sd, lr, a)
            out[r_] = a * lr.predict_proba((Z[r_, :-1] - mu) / sd)[:, 1] + (1 - a) * base[r_]
    return out
P = {}; va = yr == 2021
OBS = None
if TG in ('cold', 'heat', 'humid'):      # the station's own reports up to the day before the run (as in the overnight races)
    b = lambda n, k: TA[n][ti[di] - B - k, si]; OBS = c_([b(n, k) for n, k in ((('tmin', 1), ('wcmin', 1), ('tmin', 2), ('wcmin', 2), ('tmax', 1), ('tdmax', 1)) if TG == 'cold' else (('himax', 1), ('tmax', 1), ('tdmax', 1), ('tmin', 1), ('himax', 2), ('tdmax', 2)))]).astype(np.float32)
    LPO = oof(c_([OBS, lc, elev, reg, sea]).astype(np.float32), y)
for q, name in ((0, 'grid point'), (1, '3 x 3'), (2, '5 x 5'), (3, '9 x 9')):
    LP = {k: oof(c_([v, lc, elev, reg, sea]).astype(np.float32), y) for k, v in size_lines(q).items()}
    if OBS is not None: LP['station reports'] = LPO
    lg = c_([logit(p) for p in LP.values()]); pc = oof(c_([lg, lc, regime, reg]).astype(np.float32), y)
    ps = sets_cascade(c_([lg, lc, regime]).astype(np.float32), y, pc); P[q] = sets_cascade(c_([lg, lc, reg * 8 + sea]).astype(np.float32), y, ps)
    log(name, {k: round(roc_auc_score(y[va], p[va]), 3) for k, p in LP.items()}, 'stack', round(roc_auc_score(y[va], P[q][va]), 4))
# ---------- NOAA: the same GFS run (extended MOS and Blend are read in score_long.py) ----------
if TG == 'rain': a = V('rain', 'APCP', 3, 0) - V('rain', 'APCP', 1, 0); graw = a >= 12.7; GX = c_([lp(a), graw])
elif TG == 'snow': a = V('snow', 'SNOWW', 3, 0) - V('snow', 'SNOWW', 1, 0); graw = a >= 2.54; GX = c_([lp(a), graw])
else:
    T = c_([KF(V('temp', 'T2', h, 0)) for h in range(3)]); Td = c_([KF(V('temp', 'DPT', h, 0)) for h in range(3)]); W = c_([np.hypot(V('temp', 'U', h, 0), V('temp', 'V', h, 0)) * 2.23694 for h in range(3)])
    if TG == 'cold': w = np.nanmin(wind_chill(T, W), 1); graw = w <= 0; GX = c_([w, T.min(1), graw])
    elif TG == 'heat': w = np.nanmax(heat_index(T, Td), 1); graw = w >= 100; GX = c_([w, T.max(1), graw])
    else: w = np.nanmax(Td, 1); graw = w >= 70; GX = c_([w, np.nanmean(Td, 1), graw])
os.makedirs('saved', exist_ok=True)
np.savez(f'saved/{TG}_d{LEAD}.npz', date=np.array([x.toordinal() for x in days])[di], si=si, y=y, yr=yr, clim=clim, regime=regime, gfs_x=np.nan_to_num(GX).astype(np.float32), gfs_raw=graw, **{f'p{q}': P[q] for q in range(4)})
import joblib, sklearn
joblib.dump({'cat': f'{TG}{LEAD}', 'oof': REC['oof'], 'sets': REC['sets'], 'CLIM': CLIM, 'sklearn': sklearn.__version__}, f'saved/{TG}{LEAD}.joblib', compress=3)
log('done')
