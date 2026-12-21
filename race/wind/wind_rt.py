# SEVERE WIND, REAL-TIME Complexity race vs NOAA SPC (16 Dec 2026). Same frozen design as the hail race (hail_rt_noyday.py):
# no reanalysis, no yesterday's reports; NOAA HRRR 11 UTC inputs and 2005-2014 climatology only.
# Truth: SPC severe wind reports (any = 50 kt or damage; significant = 65 kt+). 2025: SPC preliminary daily wind reports
# (speeds mostly 'UNK', so 2025 tests 'any severe wind' only). Opponent: SPC 13 UTC wind probability and sig-wind hatching. Design: Michael Hugh Harrington (Complexity, Sets, cascades,
# multi-line). Measured values only. Answers the independent audit: every input existed before SPC's 13 UTC outlook.
#
# Inputs (all from NOAA HRRR's 11 UTC run, complete about 12:15 UTC, plus history):
#   12 UTC and 18 UTC snapshots (hrrr_rt.py): elevation layers, fuel, wind/rotation, cloud/pressure/boundary fields, and the
#   morning-to-afternoon change of each ("flows"); hourly storm forecast 13-05 UTC: rotation and graupel (hrrr_days.py,
#   hrrr_fine.py); yesterday's reports; climatology from 2005-2014 reports. No reanalysis anywhere.
# Structure:
#   Multi-line: separate models per data line (elevation layers / fuel / wind+rotation / cloud+pressure+boundary /
#     storm forecast / flows / history), each a Sets cascade (region x season), out-of-fold by year inside the learning years.
#   Elevation cross-checks inside the elevation line (layer-to-layer differences, veering, moisture depth).
#   Regime Sets: days split by fuel x shear regime; the line combiner is refit per regime and blended by how much it has seen.
#   Multi-size Complexity: the whole stack at 2.5, 7.5 and 12.5 degrees plus a fine 0.5-degree model; neighbour sizes
#     cross-check (agreement gaps, shares, strongest neighbour); fine squares feed their support upward.
# Years: learn 2015-2016 (out-of-fold by year for stacking), cross-check combiner + SPC rescaling + thresholds 2017-2018,
#   BLIND 2019-2024, and FINAL TEST 2025 (never looked at by any earlier version; SPC preliminary 2025 reports).
#   The design was frozen before this script was first run; 2025 is scored once.
import numpy as np, pandas as pd, os, time, gc, glob, io, zipfile, datetime as dtm
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
t0 = time.time(); rng = np.random.default_rng(0)
def log(*a): print(*a, round(time.time() - t0), 's', flush=True)
def logit(p): p = np.clip(np.asarray(p, np.float32), 1e-6, 1 - 1e-6); return np.log(p / (1 - p)).astype(np.float32)
NY, NX, FY, FX = 15, 27, 71, 131
F0 = np.load('../hail/feats12.npz'); lat, lon = F0['lat'], F0['lon']; M = np.zeros((NY, NX), bool); M[F0['yy'], F0['xx']] = True
days = []; d = dtm.date(2015, 1, 1)
while d <= dtm.date(2025, 12, 31): days.append(f'{d:%Y-%m-%d}'); d += dtm.timedelta(days=1)
days = np.array(days); D = len(days); dmap = {x: i for i, x in enumerate(days)}
yrd = np.array([int(x[:4]) for x in days]); mond = np.array([int(x[5:7]) for x in days])
dd, yy, xx = [a.astype(np.int32) for a in np.nonzero(np.broadcast_to(M, (D, NY, NX)))]
yr, mon = yrd[dd], mond[dd]; N = len(dd)
# ---------- truth: final SPC database 2015-2024, SPC preliminary daily reports 2025 ----------
Yc = np.zeros((D, NY, NX), bool); Ysc = Yc.copy(); Yf = np.zeros((D, FY, FX), bool); Ysf = Yf.copy()
def mark(i, la_, lo_, mg):
    a = int(round((lat[0] - la_) / 2.5)); b = int(round(((lo_ % 360) - lon[0]) / 2.5))
    if 0 <= a < NY and 0 <= b < NX:
        Yc[i, a, b] = True
        if mg >= 65: Ysc[i, a, b] = True
    a = int(round((55.0 - la_) / 0.5)); b = int(round(((lo_ % 360) - 235.0) / 0.5))
    if 0 <= a < FY and 0 <= b < FX:
        Yf[i, a, b] = True
        if mg >= 65: Ysf[i, a, b] = True
H = pd.read_csv('1955-2024_wind.csv', low_memory=False); H = H[(H.yr >= 2005) & (H.slat > 0)]
cday = (pd.to_datetime(H.date + ' ' + H.time) - pd.Timedelta(hours=6)).dt.strftime('%Y-%m-%d').values
for c_, a_, b_, m_ in zip(cday, H.slat.values, H.slon.values, H.mag.values):
    if c_ in dmap: mark(dmap[c_], a_, b_, m_)
miss25 = []
for i in np.nonzero(yrd == 2025)[0]:
    f = f"rpts2025/{days[i].replace('-', '')}.csv"
    if not os.path.exists(f): miss25.append(i); continue
    try: R_ = pd.read_csv(f)
    except Exception: R_ = pd.DataFrame(columns=['Size', 'Lat', 'Lon'])
    for s_, a_, b_ in zip(pd.to_numeric(R_.get('Speed', []), errors='coerce'), pd.to_numeric(R_.get('Lat', []), errors='coerce'), pd.to_numeric(R_.get('Lon', []), errors='coerce')):
        if np.isfinite(a_) and np.isfinite(b_): mark(i, a_, b_, s_ if np.isfinite(s_) else 0)
day_ok = np.ones(D, bool); day_ok[miss25] = False
y = Yc[dd, yy, xx]; ys = Ysc[dd, yy, xx]
log('area-days', N, 'wind', int(y.sum()), 'sig', int(ys.sum()), '| 2025 report days missing', len(miss25))
# climatology from 2005-2014 final reports (area x month), from the round-1 feature file
cl1 = np.zeros((13, NY, NX)); cl2 = np.zeros((13, NY, NX))
Hc0 = H[H.yr <= 2014]; cdc0 = (pd.to_datetime(Hc0.date + ' ' + Hc0.time) - pd.Timedelta(hours=6)).dt.strftime('%Y-%m-%d').values
ca = np.round((lat[0] - Hc0.slat.values) / 2.5).astype(int); cb = np.round(((Hc0.slon.values % 360) - lon[0]) / 2.5).astype(int)
okc = (ca >= 0) & (ca < NY) & (cb >= 0) & (cb < NX)
K0 = pd.DataFrame({'d': cdc0[okc], 'a': ca[okc], 'b': cb[okc], 'm': Hc0.mag.values[okc]})
for (d_, a_, b_), g in K0.groupby(['d', 'a', 'b']):
    mv = int(d_[5:7]); cl1[mv, a_, b_] += 1
    if (g.m >= 65).any(): cl2[mv, a_, b_] += 1
for m in range(1, 13):
    nd = ((F0['mon'] == m) & (F0['yr'] <= 2014)).sum() / M.sum()     # days in this month, 2005-2014
    cl1[m] /= max(nd, 1); cl2[m] /= max(nd, 1)
climp, climps = cl1[mon, yy, xx].astype(np.float32), cl2[mon, yy, xx].astype(np.float32)
# ---------- HRRR real-time snapshots ----------
NAMES = ['T500', 'Td850', 'lapse75', 'fzl_agl', 'mucape', 'sbcape', 'sbcin', 'pwat', 'lcl', 'el', 'srh1', 'srh3', 'shear06', 'shear01',
         'lowcld', 'midcld', 'highcld', 'prmsl', 'td2m', 'hpbl', 'ship', 'dd700', 'veer85', 'td925', 'dd850', 'T700', 'T850', 'u500', 'v500', 'mr_max']
NI = {n: i for i, n in enumerate(NAMES)}
CM = np.full((D, 2, 30, 405), np.nan, np.float32); CX = CM.copy()
for i, x in enumerate(days):
    f = f"../hail/hrrr_rt/{x.replace('-', '')}.npz"
    if os.path.exists(f):
        z = np.load(f); CM[i] = z['cm']; CX[i] = z['cx']
c405 = yy * 27 + xx
def cm(h, n): return CM[dd, h, NI[n], c405]
def cx(h, n): return CX[dd, h, NI[n], c405]
rt_ok = ~np.isnan(CM[:, 0, 0, :]).all(1)
log('HRRR real-time days present', int(rt_ok.sum()), 'of', D)
# storm forecast (hourly rotation, graupel) at 2.5 degrees
HR = np.full((D, 2, 17, 2, 405), np.nan, np.float32)
for i, x in enumerate(days):
    f = f"../hail/hrrr_cells/{x.replace('-', '')}.npy"
    if os.path.exists(f): HR[i] = np.load(f)
with np.errstate(all='ignore'):
    SF = {'uh_max': np.nanmax(HR[:, 0, :, 0, :], 1), 'uh_sum': np.nansum(HR[:, 0, :, 1, :], 1), 'uh_h25': np.sum(HR[:, 0, :, 0, :] >= 25, 1).astype(np.float32),
          'uh_h75': np.sum(HR[:, 0, :, 0, :] >= 75, 1).astype(np.float32), 'gr_max': np.nanmax(HR[:, 1, :, 0, :], 1), 'gr_sum': np.nansum(HR[:, 1, :, 1, :], 1),
          'gr_h20': np.sum(HR[:, 1, :, 0, :] >= 20, 1).astype(np.float32)}
hr_ok = ~np.all(np.isnan(HR[:, 0, :, 0, :]), axis=(1, 2)); del HR
for k in SF: SF[k][~hr_ok] = np.nan; SF[k] = np.log1p(np.maximum(SF[k][dd, c405], 0))
# ---------- data lines ----------
def L(*a): return np.column_stack(a).astype(np.float32)
lines = {}   # history line below holds climatology only
lines['elevation'] = L(*[cm(h, n) for h in (0, 1) for n in ('T500', 'T700', 'T850', 'Td850', 'td925', 'td2m', 'dd700', 'dd850', 'lapse75', 'fzl_agl', 'u500', 'v500', 'veer85', 'mr_max')],
                       cm(1, 'Td850') - cm(1, 'td925'), cm(1, 'dd700') - cm(1, 'dd850'), cm(1, 'T850') - cm(1, 'T700'), cm(1, 'td2m') - cm(1, 'Td850'),   # layer-to-layer cross-checks
                       cx(1, 'lapse75'), cx(1, 'fzl_agl'))
lines['fuel'] = L(*[np.log1p(np.maximum(f(h, n), 0)) for h in (0, 1) for n in ('mucape', 'sbcape', 'ship') for f in (cm, cx)], *[cm(h, n) for h in (0, 1) for n in ('sbcin', 'el', 'lcl', 'pwat')])
lines['wind'] = L(*[f(h, n) for h in (0, 1) for n in ('shear06', 'shear01', 'srh1', 'srh3') for f in (cm, cx)])
lines['cloud'] = L(*[cm(h, n) for h in (0, 1) for n in ('lowcld', 'midcld', 'highcld', 'prmsl', 'hpbl')])
lines['storm'] = L(*SF.values())
lines['flow'] = L(*[cm(1, n) - cm(0, n) for n in ('T500', 'Td850', 'lapse75', 'mucape', 'sbcape', 'ship', 'shear06', 'srh1', 'pwat', 'lowcld', 'prmsl', 'td2m', 'mr_max')],
                  cx(1, 'ship') - cx(0, 'ship'), cx(1, 'mucape') - cx(0, 'mucape'))
fu = cx(1, 'mucape'); shv = cm(1, 'shear06')
del CM, CX; gc.collect()
Ycf = Yc.astype(np.float32); prev = np.concatenate([np.zeros((1, NY, NX), np.float32), Ycf[:-1]]); Pp = np.pad(prev, ((0, 0), (1, 1), (1, 1)))
prev3 = sum(Pp[:, 1 + a:1 + a + NY, 1 + b:1 + b + NX] for a in (-1, 0, 1) for b in (-1, 0, 1))
prev[:] = 0; prev3[:] = 0     # NO yesterday's reports
reg = (np.digitize(lat[yy], [32.5, 42.5]) * 4 + np.digitize(lon[xx], [255, 270, 282.5])).astype(np.float32); sea = (np.digitize(mon, [3, 6, 9, 12]) % 4).astype(np.float32)
# regime Sets: fuel x shear at 18 UTC (cut points from the learning years only)
lt = (yr <= 2016) & rt_ok[dd]; qf = np.nanquantile(fu[lt], [0.5, 0.85]); qs = np.nanquantile(shv[lt], [0.5])
regime = (np.digitize(np.nan_to_num(fu), qf) * 2 + np.digitize(np.nan_to_num(shv), qs)).astype(np.float32)
# ---------- SPC ----------
S1 = np.load('spc_wind_2017_2024.npz'); S2 = np.load('spc_wind_2025_2025.npz')
sday = {x: (S1, i) for i, x in enumerate(S1['days'])}; sday.update({x: (S2, i) for i, x in enumerate(S2['days'])})
sp_a = np.full((N, 3), np.nan, np.float32)
for i in np.unique(dd):
    if days[i] in sday:
        Z_, j = sday[days[i]]; r_ = dd == i
        sp_a[r_, 0] = Z_['pmax'][j][yy[r_], xx[r_]]; sp_a[r_, 1] = Z_['pmean'][j][yy[r_], xx[r_]]; sp_a[r_, 2] = Z_['sig'][j][yy[r_], xx[r_]]
ok_a = ~np.isnan(sp_a[:, 0]) & day_ok[dd] & rt_ok[dd] & hr_ok[dd]
tr = (yr >= 2015) & (yr <= 2016) & rt_ok[dd] & hr_ok[dd]; va = (yr >= 2017) & (yr <= 2018) & ok_a
te = (yr >= 2019) & (yr <= 2024) & ok_a; fin = (yr == 2025) & ok_a
SMOKE = os.environ.get('SMOKE') == '1'
if SMOKE: te = va.copy(); fin = va.copy()   # smoke test: only the 2017-2018 settings years are scored, blind and final stay unseen
log('rows: learn', int(tr.sum()), 'choose', int(va.sum()), 'blind', int(te.sum()), 'final 2025', int(fin.sum()))
# ---------- helpers ----------
def cube(v):
    c = np.full((D, NY, NX), np.nan, np.float32); c[dd, yy, xx] = v; return c
def block(c, k, how):
    r = k // 2; P_ = np.pad(c, ((0, 0), (r, r), (r, r)), constant_values=np.nan)
    st = np.stack([P_[:, r + a:r + a + NY, r + b:r + b + NX] for a in range(-r, r + 1) for b in range(-r, r + 1)])
    with np.errstate(all='ignore'):
        out = np.nanmax(st, 0) if how == 'max' else (np.nansum(st, 0) if how == 'sum' else np.nanmean(st, 0))
    return out[dd, yy, xx]
def hgb(Xa, t, sel, w=None, it=250, leaves=24):
    m = HistGradientBoostingClassifier(max_iter=it, learning_rate=0.05, max_leaf_nodes=leaves, min_samples_leaf=300, l2_regularization=2.0,
                                       categorical_features=[Xa.shape[1] - 2, Xa.shape[1] - 1], early_stopping=False, random_state=0)
    return m.fit(Xa[sel], t[sel], sample_weight=None if w is None else w[sel])
def oof(Xa, t):
    # out-of-fold by year inside the learning years; models for later years learn both years
    p = np.zeros(len(t), np.float32)
    for yv in (2015, 2016):
        r_ = tr & (yr == yv)
        if r_.sum() == 0 or t[tr & (yr != yv)].sum() < 20: continue
        m = hgb(Xa, t, tr & (yr != yv)); p[r_] = m.predict_proba(Xa[r_])[:, 1]
    m = hgb(Xa, t, tr); r_ = ~tr; p[r_] = m.predict_proba(Xa[r_])[:, 1]; return p
def sets_cascade(Z, t, base):
    # Sets (groups) refit on top of the all-US combiner and blended by how much each Set has seen (out-of-fold by year)
    out = base.copy()
    for g in np.unique(Z[:, -1]):
        m = Z[:, -1] == g
        for yv in (2015, 2016, None):
            trm = tr & m & ((yr != yv) if yv else True); r_ = (m & tr & (yr == yv)) if yv else (m & ~tr)
            npos = t[trm].sum()
            if npos < 40 or r_.sum() == 0: continue
            mu, sd = Z[trm, :-1].mean(0), Z[trm, :-1].std(0) + 1e-6
            lr = LogisticRegression(C=0.5, max_iter=3000).fit((Z[trm, :-1] - mu) / sd, t[trm]); a = npos / (npos + 200.0)
            out[r_] = a * lr.predict_proba((Z[r_, :-1] - mu) / sd)[:, 1] + (1 - a) * base[r_]
    return out
def size_stack(k, tgt, cl, label):
    tg = (block(cube(tgt.astype(np.float32)), k, 'max') > 0) if k > 1 else tgt.astype(bool)
    clk = np.log(np.clip(block(cube(cl), k, 'max') if k > 1 else cl, 1e-5, 1)).astype(np.float32)
    hist = L(prev[dd, yy, xx], prev3[dd, yy, xx], clk) if k == 1 else L(block(np.where(M[None], prev, np.nan), k, 'sum'), clk)
    LP = {}
    for name, X_ in list(lines.items()) + [('history', hist)]:
        Xk = X_ if k == 1 else np.column_stack([np.column_stack([block(cube(X_[:, j]), k, 'mean'), block(cube(X_[:, j]), k, 'max')]) for j in range(X_.shape[1])]).astype(np.float32)
        Xk = np.column_stack([Xk, clk, reg, sea]).astype(np.float32)
        LP[name] = oof(Xk, tg); del Xk
    lg = np.column_stack([logit(p) for p in LP.values()])
    # line combiner (cascade): trees on the line outputs + regime; then regime Sets and region x season Sets
    Xc = np.column_stack([lg, clk, regime, reg]).astype(np.float32); Xc = np.column_stack([Xc, sea]).astype(np.float32)
    Xc2 = np.column_stack([lg, clk, regime, sea]).astype(np.float32)
    pc = oof(np.column_stack([lg, clk, regime, reg, sea]).astype(np.float32)[:, [*range(lg.shape[1] + 2), lg.shape[1] + 2, lg.shape[1] + 3]], tg) if False else oof(np.column_stack([lg, clk, regime, reg]).astype(np.float32), tg)
    ps = sets_cascade(np.column_stack([lg, clk, regime]).astype(np.float32), tg, pc)
    ps = sets_cascade(np.column_stack([lg, clk, reg * 4 + sea]).astype(np.float32), tg, ps)
    try: au = round(roc_auc_score(tg[te], ps[te]), 4)
    except Exception: au = None
    log(label, f'size {k}x{k}: lines', {n: round(roc_auc_score(tg[te], p[te]), 3) for n, p in LP.items()}, 'stack AUC', au)
    return ps.astype(np.float32), LP
def _csi(w, yt):
    h = (w & yt).sum(); return h / max(h + (w & ~yt).sum() + (~w & yt).sum(), 1)
def scores(p, name, tgt, cl, V, Tm):
    yt = tgt[Tm]; brier = np.mean((p[Tm] - yt) ** 2); bc = np.mean((cl[Tm] - yt) ** 2)
    cand = np.unique(np.quantile(p[V], np.linspace(0.7, 0.99995, 400))); th = max(cand, key=lambda t: _csi(p[V] >= t, tgt[V]))
    w = p[Tm] >= th; hits = (w & yt).sum(); fa = (w & ~yt).sum(); miss = (~w & yt).sum()
    return dict(method=name, AUC=round(roc_auc_score(yt, p[Tm]), 4), Brier_skill_vs_climatology=round(1 - brier / bc, 4),
                CSI=round(hits / max(hits + fa + miss, 1), 4), hit_rate=round(hits / max(hits + miss, 1), 4),
                false_alarm_ratio=round(fa / max(hits + fa, 1), 4), hits=int(hits), false_alarms=int(fa), misses=int(miss))
def lfit(Fx, tgt, V):
    Fx = np.nan_to_num(np.asarray(Fx, np.float32), copy=False); Fv = Fx[V]; mu, sd = Fv.mean(0), Fv.std(0) + 1e-6
    m = LogisticRegression(C=0.5, max_iter=3000).fit((Fv - mu) / sd, tgt[V]); out = np.empty(len(tgt), np.float32)
    for a in range(0, len(tgt), 2_000_000): out[a:a + 2_000_000] = m.predict_proba((Fx[a:a + 2_000_000] - mu) / sd)[:, 1]
    return out
# ================= fine 0.5-degree model =================
Mf = M[np.minimum((np.arange(FY)[:, None] + 2) // 5, NY - 1), np.minimum((np.arange(FX)[None, :] + 2) // 5, NX - 1)]
dsel = rt_ok & hr_ok                                                   # fine rows only on days that have the HRRR inputs
rd, ry, rx = [a.astype(np.int32) for a in np.nonzero(np.broadcast_to(Mf, (D, FY, FX)) & dsel[:, None, None])]
ay, ax = (ry + 2) // 5, (rx + 2) // 5; yr_f = yrd[rd]; mon_f = mond[rd]
arow = np.full((D, NY, NX), -1, np.int64); arow[dd, yy, xx] = np.arange(N); prow = arow[rd, ay, ax]; assert (prow >= 0).all()
FSEL = [(1, 'ship'), (1, 'mucape'), (1, 'shear06'), (1, 'srh1'), (1, 'fzl_agl'), (1, 'lapse75'), (1, 'Td850'), (1, 'pwat'), (1, 'lowcld'), (1, 'td2m'), (0, 'ship'), (0, 'mucape'), (1, 'dd700')]
NFC = len(FSEL) + 2 + 4 + 1 + 4
Xf = np.empty((len(rd), NFC), np.float32); col = 0
for h, n in FSEL:
    C = np.full((D, FY * FX), np.nan, np.float32)
    for i, x in enumerate(days):
        f = f"../hail/hrrr_rt/{x.replace('-', '')}.npz"
        if os.path.exists(f): C[i] = np.load(f)['fm'][h, NI[n]].astype(np.float32)
    v = C.reshape(D, FY, FX)[rd, ry, rx]; del C
    Xf[:, col] = np.log1p(np.maximum(v, 0)) if n in ('ship', 'mucape', 'srh1') else v; col += 1; del v
Xf[:, col] = Xf[:, 0] - Xf[:, 10]; col += 1; Xf[:, col] = Xf[:, 1] - Xf[:, 11]; col += 1     # fine flows
def fmax3(c):
    out = c.copy(); P_ = np.pad(c, ((0, 0), (1, 1), (1, 1)), constant_values=np.nan)
    for i in (-1, 0, 1):
        for j in (-1, 0, 1): out = np.fmax(out, P_[:, 1 + i:1 + i + FY, 1 + j:1 + j + FX])
    return out
for s_ in range(2):
    C = np.full((D, FY * FX), np.nan, np.float32)
    for i, x in enumerate(days):
        f = f"../hail/hrrr_fine/{x.replace('-', '')}.npy"
        if os.path.exists(f): C[i] = np.load(f, mmap_mode='r')[s_, 0]
    C = C.reshape(D, FY, FX); Xf[:, col] = np.log1p(np.maximum(C[rd, ry, rx], 0)); col += 1
    Xf[:, col] = np.log1p(np.maximum(fmax3(C)[rd, ry, rx], 0)); col += 1; del C
prevf = np.concatenate([np.zeros((1, FY, FX), np.float32), Yf[:-1].astype(np.float32)]); Pf = np.pad(prevf, ((0, 0), (1, 1), (1, 1)))
Xf[:, col] = 0.0; col += 1; del prevf, Pf     # NO yesterday's reports (column kept empty)
for v in (np.log(np.clip(climp[prow], 1e-5, 1)), np.log(np.clip(climps[prow], 1e-5, 1)), reg[prow], sea[prow]): Xf[:, col] = v; col += 1
assert col == NFC; gc.collect()
y_f = Yf[rd, ry, rx]; ys_f = Ysf[rd, ry, rx]
trf = tr[prow]; okf_rt = rt_ok[rd] & hr_ok[rd]
log('fine rows', len(rd), 'features', Xf.shape[1])
def fine_model(tgt):
    p = np.zeros(len(tgt), np.float32)
    for yv in (2015, 2016, None):
        trm = trf & ((yr_f != yv) if yv else True); pos = np.nonzero(trm & tgt)[0]; neg = np.nonzero(trm & ~tgt)[0]
        r_ = np.nonzero((trf & (yr_f == yv)) if yv else ~trf)[0]
        if len(pos) < 20 or len(r_) == 0: continue
        neg = rng.choice(neg, size=len(neg) // 5, replace=False); idx = np.r_[pos, neg]; w = np.r_[np.ones(len(pos)), np.full(len(neg), 5.0)]
        m = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=32, min_samples_leaf=300, l2_regularization=1.0,
                                           categorical_features=[Xf.shape[1] - 2, Xf.shape[1] - 1], early_stopping=False, random_state=0).fit(Xf[idx], tgt[idx], sample_weight=w)
        for a in range(0, len(r_), 2_000_000): p[r_[a:a + 2_000_000]] = m.predict_proba(Xf[r_[a:a + 2_000_000]])[:, 1]
    return p
PF = {'any': fine_model(y_f), 'sig': fine_model(ys_f)}; del Xf; gc.collect(); log('fine models done')
# SPC at the fine squares (2017-2025)
import shapefile, pyproj, shapely, shapely.geometry as sg
off = np.array([-1 / 6, 0, 1 / 6]) * 0.75
PLA = (55.0 - 0.5 * np.arange(FY))[:, None, None, None] + off[None, None, :, None] + 0 * off[None, None, None, :] + 0 * np.arange(FX)[None, :, None, None]
PLO = (235.0 + 0.5 * np.arange(FX))[None, :, None, None] + off[None, None, None, :] + 0 * off[None, None, :, None] + 0 * np.arange(FY)[:, None, None, None]
PLO = ((PLO + 180) % 360) - 180; TRN = {}
def pts(prj):
    if prj not in TRN:
        crs = pyproj.CRS.from_wkt(prj) if prj else pyproj.CRS('EPSG:4326')
        TRN[prj] = pyproj.Transformer.from_crs('EPSG:4326', crs, always_xy=True).transform(PLO.ravel(), PLA.ravel())
    return TRN[prj]
def load(zb, kind):
    zf = zipfile.ZipFile(io.BytesIO(zb)); nm = zf.namelist(); shp = [n for n in nm if n.endswith(f'_{kind}.shp')]
    if not shp: return None
    b = shp[0][:-4]; r = shapefile.Reader(shp=io.BytesIO(zf.read(b + '.shp')), dbf=io.BytesIO(zf.read(b + '.dbf')))
    prj = zf.read(b + '.prj').decode() if b + '.prj' in nm else None; out = []
    for s, rec in zip(r.shapes(), r.records()):
        if s.shapeType == 0 or not s.points: continue
        try: dn = float(rec[0])
        except Exception: dn = 10.0 if str(rec[0]).upper().startswith('SIG') else 0.0
        out.append((dn, sg.shape(s.__geo_interface__)))
    return out, prj
smax = np.full((D, FY, FX), np.nan, np.float32); smean = smax.copy(); ssig = smax.copy()
for k, x in enumerate(days):
    if int(x[:4]) < 2017: continue
    fn = f"spc_zip/{x.replace('-', '')}.zip"
    if not os.path.exists(fn) or os.path.getsize(fn) < 200: continue
    try:
        zb = open(fn, 'rb').read(); h = load(zb, 'wind'); s = load(zb, 'sigwind')
    except Exception: continue
    if h is None: continue
    pr = np.zeros(PLA.size, np.float32)
    if h[0]:
        Xp, Yp = pts(h[1])
        for dn, g in h[0]: pr = np.where(shapely.contains_xy(g, Xp, Yp), np.maximum(pr, dn / 100.0), pr)
    sgv = np.zeros(PLA.size, np.float32)
    if s is not None and s[0]:
        Xp, Yp = pts(s[1])
        for dn, g in s[0]:
            if dn > 0: sgv = np.maximum(sgv, shapely.contains_xy(g, Xp, Yp).astype(np.float32))
    pr = pr.reshape(FY, FX, 9); sgv = sgv.reshape(FY, FX, 9); smax[k] = pr.max(-1); smean[k] = pr.mean(-1); ssig[k] = sgv.mean(-1)
sp_f = np.column_stack([smax[rd, ry, rx], smean[rd, ry, rx], ssig[rd, ry, rx]]).astype(np.float32); del smax, smean, ssig
okf = ~np.isnan(sp_f[:, 0]) & day_ok[rd] & okf_rt
vaf = (yr_f >= 2017) & (yr_f <= 2018) & okf; tef = (yr_f >= 2019) & (yr_f <= 2024) & okf; finf = (yr_f == 2025) & okf
if SMOKE: tef = vaf.copy(); finf = vaf.copy()
log('SPC fine gridded')
# fine climatology for Brier baselines (2005-2014 final reports, smoothed 3 x 3)
Hc = H[H.yr <= 2014]; hy_ = np.round((55.0 - Hc.slat.values) / 0.5).astype(int); hx_ = np.round(((Hc.slon.values % 360) - 235.0) / 0.5).astype(int)
cdc = (pd.to_datetime(Hc.date + ' ' + Hc.time) - pd.Timedelta(hours=6)).dt.strftime('%Y-%m-%d').values
okh = (hy_ >= 0) & (hy_ < FY) & (hx_ >= 0) & (hx_ < FX)
k1 = pd.DataFrame({'d': cdc[okh], 'a': hy_[okh], 'b': hx_[okh], 'm': Hc.mag.values[okh]})
cf1 = np.zeros((13, FY, FX)); cf2 = np.zeros((13, FY, FX))
for (d_, a_, b_), g in k1.groupby(['d', 'a', 'b']):
    mv = int(d_[5:7]); cf1[mv, a_, b_] += 1
    if (g.m >= 65).any(): cf2[mv, a_, b_] += 1
ndm = np.array([0] + [((F0['mon'] == m) & (F0['yr'] <= 2014)).sum() / M.sum() for m in range(1, 13)])
def sm3(c):
    P_ = np.pad(c, ((0, 0), (1, 1), (1, 1))); return sum(P_[:, 1 + i:1 + i + FY, 1 + j:1 + j + FX] for i in (-1, 0, 1) for j in (-1, 0, 1)) / 9.0
cf1 = sm3(cf1) / np.maximum(ndm, 1)[:, None, None]; cf2 = sm3(cf2) / np.maximum(ndm, 1)[:, None, None]
clf1 = cf1[mon_f, ry, rx].astype(np.float32); clf2 = cf2[mon_f, ry, rx].astype(np.float32)
# ================= multi-size Complexity cascade and races =================
R = []
for tag, tgt, cl, tgt_f, clf in (('any', y, climp, y_f, clf1), ('sig', ys, climps, ys_f, clf2)):
    P = {k: size_stack(k, tgt, cl, tag)[0] for k in (1, 3, 5)}; gc.collect()
    pf = PF[tag]
    fmaxa = np.full((D, NY, NX), np.nan, np.float32); np.fmax.at(fmaxa, (rd, ay, ax), pf); up = np.nan_to_num(fmaxa[dd, yy, xx], nan=1e-6)
    fsum = np.zeros((D, NY, NX), np.float32); np.add.at(fsum, (rd, ay, ax), pf); upm = fsum[dd, yy, xx] / 25.0; del fmaxa, fsum
    cxa = np.column_stack([logit(P[1]), logit(P[3]), logit(P[5]), logit(P[1]) - logit(P[3]), logit(P[3]) - logit(P[5]),
                           block(cube(P[1]), 3, 'max') - P[1], block(cube(P[3]), 5, 'max') - P[3], logit(up), logit(upm), logit(up) - logit(P[1])])
    spa = np.column_stack([sp_a, sp_a[:, 0] > 0]).astype(np.float32)
    p_spc = lfit(spa, tgt, va); p_ours = lfit(cxa, tgt, va); p_both = lfit(np.column_stack([spa, cxa]), tgt, va)
    raw = np.nan_to_num(sp_a[:, 0] if tag == 'any' else sp_a[:, 2])
    for per, Tm in ([('BLIND 2019-2024', te), ('FINAL 2025', fin)] if tag == 'any' else [('BLIND 2019-2024', te)]):
        R.append(scores(cl, f'AREA {tag} {per}: Climatology', tgt, cl, va, Tm))
        R.append(scores(raw, f'AREA {tag} {per}: NOAA SPC 13Z, raw as issued', tgt, cl, va, Tm))
        R.append(scores(p_spc, f'AREA {tag} {per}: NOAA SPC 13Z, rescaled to area', tgt, cl, va, Tm))
        R.append(scores(P[1], f'AREA {tag} {per}: Ours real-time, one size', tgt, cl, va, Tm))
        R.append(scores(p_ours, f'AREA {tag} {per}: Ours real-time, multi-size Complexity + fine', tgt, cl, va, Tm))
        R.append(scores(p_both, f'AREA {tag} {per}: NOAA SPC + ours', tgt, cl, va, Tm))
    # fine squares
    q1, q3, q5 = P[1][prow], P[3][prow], P[5][prow]
    pfc = np.full((D, FY, FX), np.nan, np.float32); pfc[rd, ry, rx] = pf; nb = fmax3(pfc)[rd, ry, rx]; del pfc
    cxf = np.column_stack([logit(pf), logit(q1), logit(q3), logit(q5), logit(pf) - logit(q1), logit(q1) - logit(q3), logit(q3) - logit(q5), logit(nb) - logit(pf)]); del nb
    spf = np.column_stack([sp_f, sp_f[:, 0] > 0]).astype(np.float32)
    pf_spc = lfit(spf, tgt_f, vaf); pf_ours = lfit(cxf, tgt_f, vaf); pf_both = lfit(np.column_stack([spf, cxf]), tgt_f, vaf); del cxf
    rawf = np.nan_to_num(sp_f[:, 0] if tag == 'any' else sp_f[:, 2])
    for per, Tm in ([('BLIND 2019-2024', tef), ('FINAL 2025', finf)] if tag == 'any' else [('BLIND 2019-2024', tef)]):
        R.append(scores(rawf, f'FINE {tag} {per}: NOAA SPC 13Z, raw as issued', tgt_f, clf, vaf, Tm))
        R.append(scores(pf_spc, f'FINE {tag} {per}: NOAA SPC 13Z, rescaled to square', tgt_f, clf, vaf, Tm))
        R.append(scores(pf_ours, f'FINE {tag} {per}: Ours real-time, multi-size Complexity', tgt_f, clf, vaf, Tm))
        R.append(scores(pf_both, f'FINE {tag} {per}: NOAA SPC + ours', tgt_f, clf, vaf, Tm))
    del spf, pf_spc, pf_ours, pf_both; gc.collect(); log(tag, 'scored')
df = pd.DataFrame(R); pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 72)
print('\n=== REAL-TIME SEVERE WIND RACE ==='); print(df.to_string(index=False)); df.to_csv('wind_rt_SMOKE.csv' if SMOKE else 'wind_rt.csv', index=False)
log('done')
