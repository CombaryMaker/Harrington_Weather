# Heat race, version 2 (22 Dec 2026): a better forecast, so that it makes fewer false alarms at the same catch rate.
# Design: Michael Hugh Harrington (Complexity, Sets, cascades, multi-line). Patent Pending. Measured values only.
# Same test as race5.py heat: heat index of 100 F or more at any report this afternoon (18-00 UTC), May-September, 384
# stations; learn 2015-2016, settings 2017-2018, BLIND 2019-2024, FINAL 2025. Every input is out before the 12 UTC HRRR run
# is complete (about 13:15 UTC), which is before NOAA's 12 UTC GFS MOS (about 16-17 UTC).
# Added to version 1:
#   above          more elevation layers: 925, 850, 700 mb temperature, 850 and 925 mb dew point, 850 mb wind
#   earlier runs   the 09 UTC and 06 UTC HRRR runs of the same morning, for the same afternoon hours: do the runs agree?
#   this morning   the station's own reports 06-12 UTC (dew point, temperature, wind) and how far the 12 UTC run's starting
#                  state (hour 0) is from them
#   yesterday's misses   how far the HRRR forecast was from the station's reports yesterday and over the last 3 and 7 days,
#                  and today's forecast corrected by that
#   around         ring 1 (6 nearest stations) and ring 2 (the next 12): their reports and forecasts, plain and weighted
#                  toward the stations the air is coming from (850 mb wind)
#   second Complexity turn   each station's first forecast re-weighed against its neighbours' first forecasts
# What stays is chosen on the settings years 2017-2018 only (cross-validated by year). Blind years and 2025 are scored
# once, for the chosen design. This is the second heat design scored on those years.
# Usage: python3 heat2.py lines | eval | final
import numpy as np, pandas as pd, os, json, time, datetime as dtm, sys, warnings
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from wxcalc import heat_index
warnings.filterwarnings('ignore'); t0 = time.time()
def log(*a): print(*a, round(time.time() - t0), 's', flush=True)
def logit(p): p = np.clip(np.asarray(p, np.float32), 1e-6, 1 - 1e-6); return np.log(p / (1 - p)).astype(np.float32)
MODE = sys.argv[1]; THR = 100.0; MAXIT = int(os.environ.get('MAXIT', 250)); TAG = os.environ.get('TAG', 'heat2')
ST = pd.read_csv('stations.csv'); NS = len(ST)
days = []; d = dtm.date(2015, 1, 1)
while d <= dtm.date(2025, 12, 31):
    if 5 <= d.month <= 9: days.append(d)
    d += dtm.timedelta(days=1)
D = len(days)
# ---------- truth and climatology (as version 1) ----------
TR = np.load('truth.npz'); T0 = dtm.date(2005, 1, 1); TA = {k: TR[k] for k in TR.files}
ti = np.array([(x - T0).days for x in days])
with np.errstate(invalid='ignore'): truth_ok = TA['n_pm_t'][ti] >= 5; Y = (TA['himax'][ti] >= THR) & truth_ok
cdays = [T0 + dtm.timedelta(days=k) for k in range((dtm.date(2014, 12, 31) - T0).days + 1)]
ci = np.array([k for k, x in enumerate(cdays) if 5 <= x.month <= 9]); cm = np.array([cdays[k].month for k in ci])
with np.errstate(invalid='ignore'): cok = TA['n_pm_t'][ci] >= 5; cy = (TA['himax'][ci] >= THR) & cok
num = np.zeros((13, NS)); den = np.zeros((13, NS))
for m in range(5, 10): num[m] = cy[cm == m].sum(0); den[m] = cok[cm == m].sum(0)
allm = num.sum(1) / np.maximum(den.sum(1), 1); CLIM = (num + 20 * allm[:, None]) / (den + 20)
# ---------- NOAA HRRR at the stations: 12 UTC run (version 1 set), its extra layers and hour 0, the 09 and 06 UTC runs ----------
def load(setname):
    lay = [tuple(x) for x in json.load(open(f'hrrr_{setname}_layout.json'))]; col = {hn: 4 * k for k, hn in enumerate(lay)}
    A = np.full((D, NS, 4 * len(lay)), np.nan, np.float32)
    for i, x in enumerate(days):
        f = f'hrrr_{setname}/{x:%Y%m%d}.npy'
        if os.path.exists(f): A[i] = np.load(f)
    return A, col
H, COL = load('pm'); H2, COL2 = load('pm2'); H9, COL9 = load('lag09'); H6, COL6 = load('lag06')
hr_ok = ~np.isnan(H[:, :, COL[(12, 'T2')]]).all(1) & ~np.isnan(H[:, :, COL[(6, 'T2')]]).all(1)
MS = np.load('mos_pm.npz'); mi = np.array([(x - dtm.date(2015, 1, 1)).days for x in days])
M = {k: (MS[k][:, mi] if MS[k].ndim == 3 else MS[k][mi]) for k in MS.files}; mos_ok = np.isfinite(M['tmp'][2])
MO = np.load('morning.npz'); MOR = {k: MO[k][mi] for k in MO.files}
di, si = np.nonzero(truth_ok & hr_ok[:, None]); N = len(di)
yr = np.array([x.year for x in days])[di]; mon = np.array([x.month for x in days])[di]; y = Y[di, si]; ok = mos_ok[di, si]
tr = (yr >= 2015) & (yr <= 2016); va = (yr >= 2017) & (yr <= 2018) & ok; te = (yr >= 2019) & (yr <= 2024) & ok; fin = (yr == 2025) & ok
clim = CLIM[mon, si].astype(np.float32); lc = np.log(clim + 1e-4).astype(np.float32)
lat = ST.lat.values; lon = ST.lon.values; elev = ST.elev.values[si].astype(np.float32)
reg = (np.digitize(lat[si], [33, 40]) * 4 + np.digitize(lon[si], [-110, -97, -85])).astype(np.float32); sea = (mon - 5).astype(np.float32)
log('rows', N, 'learn', int(tr.sum()), 'settings', int(va.sum()), 'blind', int(te.sum()), 'final', int(fin.sum()), 'event rate', round(float(y.mean()), 4),
    '| HRRR days: 12Z', int(hr_ok.sum()), 'extra layers', int((~np.isnan(H2[:, :, COL2[(6, 'T925')]]).all(1)).sum()),
    '09Z run', int((~np.isnan(H9[:, :, COL9[(12, 'T2')]]).all(1)).sum()), '06Z run', int((~np.isnan(H6[:, :, COL6[(12, 'T2')]]).all(1)).sum()))
def KF(k): return (k - 273.15) * 1.8 + 32
def lp(x): return np.log1p(np.maximum(x, 0))
def nmax(*a): return np.nanmax(np.column_stack(a), 1)
def E(n, h, q): return H[di, si, COL[(h, n)] + q]
def E2(n, h, q): return H2[di, si, COL2[(h, n)] + q]
HRS = range(6, 13)
# ---------- whole-map values (day x station), needed for yesterday's misses and for the neighbours ----------
TP = np.stack([KF(H[:, :, COL[(h, 'T2')]]) for h in HRS]); DP = np.stack([KF(H[:, :, COL[(h, 'Td2')]]) for h in HRS])
HIX = np.nanmax(heat_index(TP, DP), 0).astype(np.float32); TX = np.nanmax(TP, 0); TDX = np.nanmax(DP, 0)          # HRRR's own afternoon maxima at the point
OH, OT, OD = TA['himax'][ti], TA['tmax'][ti], TA['tdmax'][ti]                                                   # the station's reports, same afternoon
EH, ET, ED = OH - HIX, OT - TX, OD - TDX                                                                        # the forecast's miss on each day (known the next day)
def back(G, L):                                                                                                 # value L days earlier, same season only
    out = np.full_like(G, np.nan)
    for k in range(L, D):
        if (days[k] - days[k - L]).days == L: out[k] = G[k - L]
    return out
def past_mean(G, n): return np.nanmean(np.stack([back(G, L) for L in range(1, n + 1)]), 0)
EH1, ET1, ED1 = back(EH, 1), back(ET, 1), back(ED, 1); EH3, ET3, ED3 = past_mean(EH, 3), past_mean(ET, 3), past_mean(ED, 3)
EH7, ET7, ED7 = past_mean(EH, 7), past_mean(ET, 7), past_mean(ED, 7)
YH, YD = TA['himax'][ti - 1], TA['tdmax'][ti - 1]                                                               # yesterday afternoon's reports
# neighbours: ring 1 = the 6 nearest stations, ring 2 = the next 12
la, lo = np.radians(lat), np.radians(lon)
dist = 6371 * np.arccos(np.clip(np.sin(la)[:, None] * np.sin(la)[None] + np.cos(la)[:, None] * np.cos(la)[None] * np.cos(lo[:, None] - lo[None]), -1, 1))
NB = np.argsort(dist, 1)[:, 1:19]                                                                               # (station, 18 neighbours), nearest first
bx = np.cos(la)[:, None] * (lo[NB] - lo[:, None]); by = la[NB] - la[:, None]; bn = np.hypot(bx, by) + 1e-9; bx, by = bx / bn, by / bn   # unit vector toward each neighbour (east, north)
U8, V8 = H2[:, :, COL2[(6, 'U850')] + 3], H2[:, :, COL2[(6, 'V850')] + 3]; sp = np.hypot(U8, V8) + 1e-6       # 850 mb wind at 18 UTC, 93 km mean
ALN = -(U8[:, :, None] * bx[None] + V8[:, :, None] * by[None]) / sp[:, :, None]                                 # +1 = the neighbour is straight upwind
WUP = np.exp(2 * np.nan_to_num(ALN)) * np.exp(-dist[np.arange(NS)[:, None], NB] / 400.0)[None]                  # weight: upwind and near counts most
def around(G):
    Q = G[:, NB]; okq = np.isfinite(Q)
    r1 = np.nanmean(Q[:, :, :6], 2); r2 = np.nanmean(Q[:, :, 6:], 2)
    up = np.nansum(np.where(okq, Q * WUP, 0), 2) / np.maximum(np.where(okq, WUP, 0).sum(2), 1e-9); up[~okq.any(2)] = np.nan
    return r1, r2, up
def Rw(G): return G[di, si]
# ---------- data lines ----------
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
    # above: the elevation layers
    t85 = {h: KF(E('T850', h, q)) for h in (6, 9, 12)}; t92 = {h: KF(E2('T925', h, q)) for h in (6, 9, 12)}; t70 = {h: KF(E2('T700', h, q)) for h in (6, 9, 12)}
    d85 = {h: KF(E2('Td850', h, q)) for h in (6, 9, 12)}; d92 = {h: KF(E2('Td925', h, q)) for h in (6, 9, 12)}
    L['above'] = ([t92[6], t92[12], t85[9], t70[6], t70[12], d85[6], d85[12], d92[6], d92[12]]
                  + [T[9] - t92[9], t92[9] - t85[9], t85[9] - t70[9], t85[9] - d85[9], t92[9] - d92[9], Td[9] - d92[9], Td[9] - d85[9]]
                  + [E2('U850', 6, q), E2('V850', 6, q), E2('U850', 12, q), E2('V850', 12, q), np.hypot(E2('U850', 9, q), E2('V850', 9, q))])
    # earlier runs of the same morning, same afternoon hours (18, 21, 00 UTC)
    t9 = [KF(H9[di, si, COL9[(h, 'T2')] + q]) for h in (9, 12, 15)]; d9 = [KF(H9[di, si, COL9[(h, 'Td2')] + q]) for h in (9, 12, 15)]
    t6 = [KF(H6[di, si, COL6[(h, 'T2')] + q]) for h in (12, 15)]; d6 = [KF(H6[di, si, COL6[(h, 'Td2')] + q]) for h in (12, 15)]
    h12 = [HI[6], HI[9], HI[12]]; h9 = [heat_index(a, b) for a, b in zip(t9, d9)]; h6 = [heat_index(a, b) for a, b in zip(t6, d6)]
    runs21 = np.column_stack([h12[1], h9[1], h6[1]])
    L['earlier runs'] = (h9 + h6 + [h12[k] - h9[k] for k in range(3)] + [h9[k] - h6[k] for k in range(2)] + [d9[1], d6[1], Td[9] - d9[1], T[9] - t9[1]]
                         + [np.nanmax(runs21, 1) - np.nanmin(runs21, 1), np.nanmean(runs21, 1), nmax(*h9), nmax(*h6)])
    return {k: np.column_stack(v).astype(np.float32) for k, v in L.items()}
def station_lines():
    def B(name, back_): return TA[name][ti[di] - back_, si]
    L = {}
    L['station reports'] = [B('himax', 1), B('tmax', 1), B('tdmax', 1), B('ts', 1), B('tmin', 1), B('himax', 2), B('tdmax', 2), B('tmin', 2)]
    mt, md, mk = Rw(MOR['t_last']), Rw(MOR['td_last']), Rw(MOR['kt_last']); a_t, a_d = KF(E2('T2', 0, 0)), KF(E2('Td2', 0, 0))
    L['this morning'] = [mt, md, Rw(MOR['td_mmax']), Rw(MOR['td_mmin']), Rw(MOR['t_mmin']), mk, mt - md, mt - a_t, md - a_d, a_t, a_d,
                         md - Rw(back(MOR['td_last'], 1)), mt - Rw(back(MOR['t_last'], 1))]
    hx, tx, dx = Rw(HIX), Rw(TX), Rw(TDX)
    L["yesterday's misses"] = [Rw(G) for G in (EH1, ET1, ED1, EH3, ET3, ED3, EH7, ET7, ED7)] + [Rw(back(HIX, 1)), hx + np.nan_to_num(Rw(EH7)), hx + np.nan_to_num(Rw(EH1)),
                              heat_index(tx + np.nan_to_num(Rw(ET7)), dx + np.nan_to_num(Rw(ED7))), heat_index(tx + np.nan_to_num(Rw(ET3)), dx + np.nan_to_num(Rw(ED3)))]
    ar = []
    for G in (YH, YD, MOR['td_last'], HIX, TDX, EH1, ED1):
        r1, r2, up = around(G); ar += [Rw(r1), Rw(r2), Rw(up)]
    r1h, _, uph = around(HIX); r1d, _, upd = around(MOR['td_last'])
    L['around'] = ar + [hx - Rw(r1h), hx - Rw(uph), md - Rw(r1d), md - Rw(upd)]
    return {k: np.column_stack(v).astype(np.float32) for k, v in L.items()}
t9_ = np.nan_to_num(KF(E('T2', 9, 0)), nan=80.0); d9_ = np.nan_to_num(KF(E('Td2', 9, 0)), nan=55.0)
regime = (np.digitize(t9_, [80, 90]) * 3 + np.digitize(d9_, [55, 65])).astype(np.float32)
def hgb(Xa, t, sel):
    return HistGradientBoostingClassifier(max_iter=MAXIT, learning_rate=0.05, max_leaf_nodes=24, min_samples_leaf=200, l2_regularization=2.0,
                                          categorical_features=[Xa.shape[1] - 2, Xa.shape[1] - 1], early_stopping=False, random_state=0).fit(Xa[sel], t[sel])
def oof(Xa, t):
    p = np.zeros(len(t), np.float32)
    for yv in (2015, 2016):
        r_ = tr & (yr == yv); p[r_] = hgb(Xa, t, tr & (yr != yv)).predict_proba(Xa[r_])[:, 1]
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
V1_SIZE = ['temperature', 'moisture', 'heat index', 'wind/mixing', 'cloud/sun', 'storms', 'flows']; NEW_SIZE = ['above', 'earlier runs']
V1_ST = ['station reports']; NEW_ST = ['this morning', "yesterday's misses", 'around']
LINEF = f'{TAG}_lines.npz'
if MODE == 'lines':
    out = {}
    for k, v in station_lines().items():
        out[f's|{k}'] = oof(np.column_stack([v, lc, elev, reg, sea]).astype(np.float32), y)
        log('station line', k, v.shape[1], 'values | settings-year AUC', round(roc_auc_score(y[va], out[f's|{k}'][va]), 4))
    for q in range(4):
        for k, v in size_lines(q).items(): out[f'{q}|{k}'] = oof(np.column_stack([v, lc, elev, reg, sea]).astype(np.float32), y)
        log(f'size {q} lines, settings-year AUC', {k: round(roc_auc_score(y[va], out[f"{q}|{k}"][va]), 3) for k in V1_SIZE + NEW_SIZE})
    np.savez(LINEF, **out); log('line forecasts saved'); sys.exit()
LP = np.load(LINEF)
def build(size_names, st_names, turn2):
    P = {}; PS = {}
    for q in range(4):
        lg = np.column_stack([logit(LP[f'{q}|{k}']) for k in size_names] + [logit(LP[f's|{k}']) for k in st_names])
        pc = oof(np.column_stack([lg, lc, regime, reg]).astype(np.float32), y)
        ps = sets_cascade(np.column_stack([lg, lc, regime]).astype(np.float32), y, pc)
        ps = sets_cascade(np.column_stack([lg, lc, reg * 5 + sea]).astype(np.float32), y, ps)
        P[q] = ps; PS[q] = sets_cascade(np.column_stack([lg, lc, si]).astype(np.float32), y, ps)
    cols = [logit(P[q]) for q in range(4)] + [logit(PS[q]) for q in range(4)] + [logit(P[0]) - logit(P[1]), logit(P[1]) - logit(P[2]), logit(P[2]) - logit(P[3]), lc]
    if turn2:   # second Complexity turn: the first forecast (mean over the sizes) set against the neighbours' first forecasts
        f1 = np.mean(np.column_stack([logit(PS[q]) for q in range(4)]), 1); G = np.full((D, NS), np.nan, np.float32); G[di, si] = f1
        r1, r2, up = around(G); a1, a2, au = Rw(r1), Rw(r2), Rw(up)
        X2 = np.column_stack([f1, a1, a2, au, f1 - a1, f1 - au, a1 - a2, lc, regime, reg]).astype(np.float32)
        p2 = oof(X2, y); p2 = sets_cascade(np.column_stack([f1, a1, a2, au, lc, regime]).astype(np.float32), y, p2)
        cols += [logit(p2), logit(p2) - f1]
    return np.column_stack(cols), P[0]
def lfit(Fx, t, Vfit, apply=None):
    Fx = np.nan_to_num(np.asarray(Fx, np.float32)); mu, sd = Fx[Vfit].mean(0), Fx[Vfit].std(0) + 1e-6
    m = LogisticRegression(C=0.5, max_iter=3000).fit((Fx[Vfit] - mu) / sd, t[Vfit]); A = slice(None) if apply is None else apply
    return m.predict_proba((Fx[A] - mu) / sd)[:, 1].astype(np.float32)
def at_hit_rate(p, yt, hr):    # false-alarm ratio and false alarms at the cut-off that catches the share hr of the events
    th = np.quantile(p[yt], 1 - hr); w = p >= th; h = (w & yt).sum(); fa = (w & ~yt).sum(); return fa / max(h + fa, 1), int(fa), int(h)
def best_csi(p, yt):
    best = 0
    for t in np.unique(np.quantile(p, np.linspace(0.2, 0.9999, 800))):
        w = p >= t; h = (w & yt).sum(); c = h / max(h + (w & ~yt).sum() + (~w & yt).sum(), 1); best = max(best, c)
    return best
CONFIGS = {'A version 1 lines': (V1_SIZE, V1_ST, False), 'B all new lines': (V1_SIZE + NEW_SIZE, V1_ST + NEW_ST, False),
           'C all new lines + second turn': (V1_SIZE + NEW_SIZE, V1_ST + NEW_ST, True)}
if MODE == 'eval':
    res = {}
    for name, (sn, stn, t2) in CONFIGS.items():
        cx, _ = build(sn, stn, t2); np.save(f'{TAG}_cx_{name[0]}.npy', cx)
        pcv = np.zeros(N, np.float32)                                    # settings years only, cross-validated by year
        for yv in (2017, 2018): pcv[va & (yr == yv)] = lfit(cx, y, va & (yr != yv), va & (yr == yv))
        yt = y[va]; p = pcv[va]; bs = 1 - np.mean((p - yt) ** 2) / np.mean((clim[va] - yt) ** 2); far, fa, h = at_hit_rate(p, yt, 0.80)
        res[name] = dict(AUC=round(float(roc_auc_score(yt, p)), 4), Brier_skill=round(float(bs), 4), best_CSI=round(float(best_csi(p, yt)), 4),
                         false_alarm_ratio_at_80pct_hits=round(float(far), 4), false_alarms_at_80pct_hits=fa)
        log('SETTINGS YEARS 2017-2018 (cross-validated)', name, res[name])
    choice = max(res, key=lambda k: res[k]['Brier_skill']); json.dump(dict(results=res, chosen=choice), open(f'{TAG}_choice.json', 'w'), indent=1)
    log('chosen on the settings years (highest Brier skill):', choice); sys.exit()
# ---------- final: the chosen design, scored once on the blind years and on 2025 ----------
choice = json.load(open(f'{TAG}_choice.json'))['chosen']; cx = np.load(f'{TAG}_cx_{choice[0]}.npy'); assert len(cx) == N
cx1 = np.load(f'{TAG}_cx_A.npy')
p_ours = lfit(cx, y, va)
Z1 = np.load('heat_sizes.npz'); assert len(Z1['p0']) == N
cxv1 = np.column_stack([logit(Z1[f'p{q}']) for q in range(4)] + [logit(Z1[f's{q}']) for q in range(4)]
                       + [logit(Z1['p0']) - logit(Z1['p1']), logit(Z1['p1']) - logit(Z1['p2']), logit(Z1['p2']) - logit(Z1['p3']), lc]); p_v1 = lfit(cxv1, y, va)
def Mr(a): return a[di, si]
mt = np.column_stack([Mr(M['tmp'][a]) for a in range(3)]); md = np.column_stack([Mr(M['dpt'][a]) for a in range(3)])
tmx = np.nanmax(mt, 1); dmx = np.nanmax(md, 1); dmn = np.nanmean(md, 1)
mhi = np.fmax(np.nanmax(heat_index(mt, md), 1), heat_index(tmx, dmn)); mos_raw = (mhi >= THR).astype(np.float32); mos_feat = np.column_stack([mhi, tmx, dmx, dmn, mos_raw])
hT = np.column_stack([KF(E('T2', h, 0)) for h in HRS]); hD = np.column_stack([KF(E('Td2', h, 0)) for h in HRS])
hhi = np.nanmax(heat_index(hT, hD), 1); hrrr_raw = (hhi >= THR).astype(np.float32); hrrr_feat = np.column_stack([hhi, np.nanmax(hT, 1), hrrr_raw])
p_mos = lfit(mos_feat, y, va); p_hrrr = lfit(hrrr_feat, y, va); p_both = lfit(np.column_stack([mos_feat, cx]), y, va)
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
MOSN = 'NOAA GFS MOS 12Z heat index (from its temperature and dew point)'; HRN = 'NOAA HRRR 12Z heat index at the station'
Rws = []; Fw = []
for per, Tm in (('BLIND 2019-2024', te), ('FINAL 2025', fin)):
    Rws.append(scores(clim, f'{per}: Climatology (station x month)', Tm))
    Rws.append(scores(mos_raw, f'{per}: {MOSN}, raw', Tm, binary=True)); Rws.append(scores(p_mos, f'{per}: {MOSN}, rescaled', Tm))
    Rws.append(scores(hrrr_raw, f'{per}: {HRN}, raw', Tm, binary=True)); Rws.append(scores(p_hrrr, f'{per}: {HRN}, rescaled', Tm))
    Rws.append(scores(p_v1, f'{per}: Ours, version 1', Tm)); Rws.append(scores(p_ours, f'{per}: Ours, version 2', Tm))
    Rws.append(scores(p_both, f'{per}: NOAA MOS + ours (version 2)', Tm))
    yt = y[Tm]
    for hr in (0.6, 0.7, 0.8, 0.9):                               # like for like: false alarms at the same share of heat afternoons caught
        for nm, p in ((f'{MOSN}, rescaled', p_mos), (f'{HRN}, rescaled', p_hrrr), ('Ours, version 1', p_v1), ('Ours, version 2', p_ours)):
            far, fa, h = at_hit_rate(p[Tm], yt, hr); Fw.append(dict(period=per, hit_rate=hr, method=nm, false_alarm_ratio=round(float(far), 4), false_alarms=fa, hits=h))
    for nm, raw in ((f'{MOSN}, raw', mos_raw), (f'{HRN}, raw', hrrr_raw)):   # and at the catch rate of each of NOAA's raw forecasts
        w = raw[Tm] >= 0.5; h0 = (w & yt).sum(); fa0 = (w & ~yt).sum(); hr = h0 / yt.sum()
        Fw.append(dict(period=per, hit_rate=round(float(hr), 4), method=nm + ' (as issued)', false_alarm_ratio=round(float(fa0 / max(h0 + fa0, 1)), 4), false_alarms=int(fa0), hits=int(h0)))
        for nm2, p in (('Ours, version 1', p_v1), ('Ours, version 2', p_ours)):
            far, fa, h = at_hit_rate(p[Tm], yt, hr); Fw.append(dict(period=per, hit_rate=round(float(hr), 4), method=nm2 + ' at the same hit rate', false_alarm_ratio=round(float(far), 4), false_alarms=fa, hits=h))
df = pd.DataFrame(Rws); fw = pd.DataFrame(Fw); pd.set_option('display.width', 260); pd.set_option('display.max_colwidth', 95)
print(f'\n=== HEAT RACE, VERSION 2 (chosen design: {choice}) ==='); print(df.to_string(index=False))
print('\n=== FALSE ALARMS AT THE SAME CATCH RATE ==='); print(fw.to_string(index=False))
df.to_csv(f'{TAG}_rt.csv', index=False); fw.to_csv(f'{TAG}_false_alarms.csv', index=False); log('done')
