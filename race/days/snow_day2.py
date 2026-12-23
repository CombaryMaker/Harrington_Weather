# TWO DAYS AHEAD (tomorrow evening, 00-06 UTC): snow (0.10 inch melted with snow reported, October to April). THR=0.25 TAG=heavysnow gives heavy snow.
# Michael Hugh Harrington (Sets, Cascades, Multi-Line, multi-size Complexity). Patent Pending. Measured values only.
# License: LICENSE.txt (free for weather-related use). The tutorial with every step in words: https://michaelharrington.com/climate.html
# Input: NOAA HRRR, 18 UTC run of the day before the evening's date, hours 27, 30, 33, 36, amounts counted from hour 24 (hrrr_day2.py).
# The files keep tonight's hour names: 3, 6, 9, 12 below stand for hours 27, 30, 33, 36 of that run.
# Years: learn 13 Jul 2018-2020 (out-of-fold in two parts: 2018 with 2019; 2020), settings 2021, blind 2022-2024, final 2025.
# NOAA's side: GFS MOS 18 UTC of the same run day at leads 30, 33, 36, and HRRR's own amount; as issued and rescaled. Never given our inputs.
# Writes saved/<tag>_day2_scores.csv (the score table) and saved/<tag>_day2.npz (every forecast, for tune_and_score.py).
# Usage: python3 snow_day2.py
import numpy as np, pandas as pd, os, glob, time, re, datetime as dtm, sys
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
t0 = time.time()
def log(*a): print(*a, round(time.time() - t0), 's', flush=True)
def logit(p): p = np.clip(np.asarray(p, np.float32), 1e-6, 1 - 1e-6); return np.log(p / (1 - p)).astype(np.float32)
THR = float(os.environ.get('THR', '0.10')); TAG = os.environ.get('TAG', 'snow')
ST = pd.read_csv('stations.csv'); NS = len(ST); sidx = {s: i for i, s in enumerate(ST.sid)}
days = []; d = dtm.date(2018, 7, 13)
while d <= dtm.date(2025, 12, 31):
    if d.month >= 10 or d.month <= 4: days.append(d)
    d += dtm.timedelta(days=1)
D = len(days); dmap = {x: i for i, x in enumerate(days)}
SNOW = re.compile(r'(?<!BL)(?<!DR)SN')
def nights(files, d0, d1):
    out = {}
    for f in files:
        try: A = pd.read_csv(f, usecols=['station', 'valid', 'p01i', 'wxcodes'])
        except Exception: continue
        if A.empty: continue
        A['t'] = pd.to_datetime(A.valid); A['p'] = pd.to_numeric(A.p01i, errors='coerce').fillna(0.0)
        A['sn'] = A.wxcodes.fillna('').astype(str).str.contains(SNOW)
        sh = A.t - pd.Timedelta(minutes=1)
        A = A[sh.dt.hour < 6]; A['night'] = (sh[sh.dt.hour < 6] - pd.Timedelta(days=1)).dt.date
        g = A.groupby(['station', 'night']).agg(s=('p', 'sum'), c=('p', 'size'), sn=('sn', 'max'))
        for (s, n), r in g.iterrows():
            if s in sidx and d0 <= n <= d1: out[(sidx[s], n)] = (r.s, r.c, r.sn)
    return out
ns = nights(sorted(glob.glob('asos/20[12][0-9]_*.csv')), days[0], days[-1])
RS = np.full((D, NS), np.nan, np.float32); SN = np.zeros((D, NS), bool)
for (s, n), (v, c, sn) in ns.items():
    if n in dmap and c >= 5: RS[dmap[n], s] = v; SN[dmap[n], s] = sn
truth_ok = ~np.isnan(RS); Y = (RS >= THR) & SN
cn = nights(sorted(glob.glob('asos/200[5-9]_*.csv') + glob.glob('asos/201[0-4]_*.csv')), dtm.date(2005, 1, 1), dtm.date(2014, 12, 31))
num = np.zeros((13, NS)); den = np.zeros((13, NS))
for (s, n), (v, c, sn) in cn.items():
    if c >= 5 and (n.month >= 10 or n.month <= 4): num[n.month, s] += (v >= THR) and sn; den[n.month, s] += 1
allm = num.sum(1) / np.maximum(den.sum(1), 1); CLIM = (num + 20 * allm[:, None]) / (den + 20)
log('station-nights with truth', int(truth_ok.sum()), 'snow nights', int(Y[truth_ok].sum()), '| climatology nights', int(den.sum()))
ENV = ['APCP', 'WEASD', 'CSNOW', 'CFRZR', 'CPOFP', 'T2', 'T925', 'T850', 'T700', 'Td2', 'REFC', 'SNOD']; EH = [3, 6, 9, 12]; NF = len(ENV)
H = np.full((D, NS, NF * 4 * 4), np.nan, np.float32)
for i, x in enumerate(days):
    f = f'day2/hrrr_snow/{x:%Y%m%d}.npy'
    if os.path.exists(f): H[i] = np.load(f)
def env(f, h, q): return H[:, :, (EH.index(h) * NF + ENV.index(f)) * 4 + q]
hr_ok = ~np.isnan(env('APCP', 12, 0)).all(1) & ~np.isnan(env('WEASD', 12, 0)).all(1)
MQ = np.full((D, NS), np.nan, np.float32); MP = MQ.copy(); MS = MQ.copy(); MZ = MQ.copy(); MT = MQ.copy(); MTMP = MQ.copy()
for f in glob.glob('mos/K*_*.csv'):
    s = f.split('/')[-1][1:4]
    if s not in sidx: continue
    try: A = pd.read_csv(f)
    except Exception: continue
    if A.empty or 'pos' not in A.columns: continue
    A['rt'] = pd.to_datetime(A.runtime); A['lead'] = ((pd.to_datetime(A.ftime) - A.rt).dt.total_seconds() / 3600).round()
    A['lead'] = A['lead'] - 24; A['rt'] = A.rt + pd.Timedelta(days=1)      # day 2: the run of the day before, 24 hours further out
    A['day'] = A.rt.dt.date
    for c in ['p06', 'q06', 'pos', 'poz', 'tmp']: A[c] = pd.to_numeric(A[c], errors='coerce')
    A['isS'] = A.typ.fillna('').astype(str).str.strip().eq('S').astype(float)
    w = A[A.lead.isin([6, 9, 12])].groupby('day').agg(pos=('pos', 'mean'), poz=('poz', 'mean'), isS=('isS', 'max'))
    a12 = A[A.lead == 12].set_index('day'); a6 = A[A.lead == 6].set_index('day')
    for day, r in w.iterrows():
        if day in dmap and day in a12.index:
            k = dmap[day]; j = sidx[s]; rr = a12.loc[day]
            if isinstance(rr, pd.DataFrame): rr = rr.iloc[0]
            MQ[k, j] = rr.q06; MP[k, j] = rr.p06; MS[k, j] = r.pos; MZ[k, j] = r.poz; MT[k, j] = r.isS
            if day in a6.index:
                t6 = a6.loc[day]; MTMP[k, j] = (t6.iloc[0] if isinstance(t6, pd.DataFrame) else t6).tmp
mos_ok = ~np.isnan(MP) & ~np.isnan(MS)
log('MOS station-nights', int(mos_ok.sum()), '| HRRR days', int(hr_ok.sum()), 'of', D)
di, si = np.nonzero(truth_ok & hr_ok[:, None]); N = len(di)
yr = np.array([x.year for x in days])[di]; mon = np.array([x.month for x in days])[di]; y = Y[di, si]; ok = mos_ok[di, si]
tr = (yr >= 2018) & (yr <= 2020); va = (yr == 2021) & ok; te = (yr >= 2022) & (yr <= 2024) & ok; fin = (yr == 2025) & ok
yf = np.where(yr == 2018, 2019, yr)          # the part-year 2018 goes with 2019 for the out-of-fold split
clim = CLIM[mon, si].astype(np.float32); lc = np.log(clim + 1e-4).astype(np.float32)
lat = ST.lat.values[si]; lon = ST.lon.values[si]; elev = ST.elev.values[si].astype(np.float32)
reg = (np.digitize(lat, [33, 40]) * 4 + np.digitize(lon, [-110, -97, -85])).astype(np.float32); sea = np.digitize(mon, [2, 4, 10, 12]).astype(np.float32)
log('rows', N, 'learn', int(tr.sum()), 'choose', int(va.sum()), 'blind', int(te.sum()), 'final', int(fin.sum()), 'snow rate', round(float(y.mean()), 4))
def R(a): return a[di, si]
def lp(x): return np.log1p(np.maximum(x, 0))
def size_lines(q):
    L = {}
    L['precip'] = np.column_stack([lp(R(env('APCP', h, q))) for h in EH] + [lp(R(env('APCP', 12, q)) - R(env('APCP', 6, q)))])
    L['snow'] = np.column_stack([lp(R(env('WEASD', h, q))) for h in EH] + [lp(R(env('WEASD', 12, q)) - R(env('WEASD', 6, q)))]
                                + [R(env('CSNOW', h, q)) for h in EH] + [R(env('CPOFP', h, q)) for h in EH])
    L['elevation temps'] = np.column_stack([R(env(f, h, q)) for f in ('T2', 'T925', 'T850', 'T700') for h in (6, 12)]
                                           + [R(env('T850', 9, q) - env('T2', 9, q)), R(env('T925', 9, q) - env('T2', 9, q))])
    L['ice'] = np.column_stack([R(env('CFRZR', h, q)) for h in EH])
    L['moisture/storms'] = np.column_stack([R(env('Td2', h, q)) for h in EH] + [R(env('REFC', h, q)) for h in EH])
    L['ground'] = np.column_stack([lp(R(env('SNOD', h, q)) * 100) for h in (3, 12)])
    L['flow'] = np.column_stack([R(env('T2', 12, q) - env('T2', 3, q)), R(env('T850', 12, q) - env('T850', 3, q)),
                                 R(env('REFC', 12, q) - env('REFC', 3, q)), R(env('CPOFP', 12, q) - env('CPOFP', 3, q))])
    return {k: v.astype(np.float32) for k, v in L.items()}
t9 = np.nan_to_num(R(env('T2', 9, 0)), nan=280.0); ap = np.nan_to_num(R(env('APCP', 12, 0)) - R(env('APCP', 6, 0)), nan=0)
regime = (np.digitize(t9, [271.15, 275.15]) * 2 + (ap > 1.0)).astype(np.float32)
def hgb(Xa, t, sel):
    return HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_leaf_nodes=24, min_samples_leaf=200, l2_regularization=2.0,
                                          categorical_features=[Xa.shape[1] - 2, Xa.shape[1] - 1], early_stopping=False, random_state=0).fit(Xa[sel], t[sel])
def oof(Xa, t):
    p = np.zeros(len(t), np.float32)
    for yv in (2019, 2020):
        r_ = tr & (yf == yv)
        if r_.sum() == 0 or t[tr & (yf != yv)].sum() < 20: continue
        p[r_] = hgb(Xa, t, tr & (yf != yv)).predict_proba(Xa[r_])[:, 1]
    r_ = ~tr; p[r_] = hgb(Xa, t, tr).predict_proba(Xa[r_])[:, 1]; return p
def sets_cascade(Z, t, base):
    out = base.copy()
    for g in np.unique(Z[:, -1]):
        m = Z[:, -1] == g
        for yv in (2019, 2020, None):
            trm = tr & m & ((yf != yv) if yv else True); r_ = (m & tr & (yf == yv)) if yv else (m & ~tr)
            npos = t[trm].sum()
            if npos < 30 or r_.sum() == 0: continue
            mu, sd = Z[trm, :-1].mean(0), Z[trm, :-1].std(0) + 1e-6
            lr = LogisticRegression(C=0.5, max_iter=3000).fit((Z[trm, :-1] - mu) / sd, t[trm]); a = npos / (npos + 200.0)
            out[r_] = a * lr.predict_proba((Z[r_, :-1] - mu) / sd)[:, 1] + (1 - a) * base[r_]
    return out
SZ = f'saved/{TAG}_day2_sizes.npz'; os.makedirs('saved', exist_ok=True); P = {}                       # a finished training is read back, not repeated
if os.path.isfile(SZ): _z = np.load(SZ); P = {q: _z[f'p{q}'] for q in range(4)}; assert len(P[0]) == N; log('trained size forecasts read from', SZ)
for q, name in [] if P else ((0, 'point'), (1, '9 km'), (2, '33 km'), (3, '93 km')):
    LP = {k: oof(np.column_stack([v, lc, elev, reg, sea]).astype(np.float32), y) for k, v in size_lines(q).items()}
    lg = np.column_stack([logit(p) for p in LP.values()])
    pc = oof(np.column_stack([lg, lc, regime, reg]).astype(np.float32), y)
    ps = sets_cascade(np.column_stack([lg, lc, regime]).astype(np.float32), y, pc)
    ps = sets_cascade(np.column_stack([lg, lc, reg * 5 + sea]).astype(np.float32), y, ps)
    P[q] = ps
    try: log(f'size {name}: lines', {k: round(roc_auc_score(y[te], p[te]), 3) for k, p in LP.items()}, 'stack AUC', round(roc_auc_score(y[te], ps[te]), 4))
    except Exception: log(f'size {name} done')
np.savez(SZ, **{f'p{q}': P[q] for q in range(4)})
cx = np.column_stack([logit(P[q]) for q in range(4)] + [logit(P[0]) - logit(P[1]), logit(P[1]) - logit(P[2]), logit(P[2]) - logit(P[3]), lc])
def lfit(Fx, t, V):
    Fx = np.nan_to_num(np.asarray(Fx, np.float32)); mu, sd = Fx[V].mean(0), Fx[V].std(0) + 1e-6
    return LogisticRegression(C=0.5, max_iter=3000).fit((Fx[V] - mu) / sd, t[V]).predict_proba((Fx - mu) / sd)[:, 1].astype(np.float32)
mq = np.nan_to_num(R(MQ), nan=0); mp = np.nan_to_num(R(MP)); ms = np.nan_to_num(R(MS)); mz = np.nan_to_num(R(MZ)); mt = np.nan_to_num(R(MT))
mtmp = np.nan_to_num(R(MTMP), nan=40)
qcat = 2 if THR < 0.25 else 3                                   # MOS q06 categories: 2 = 0.10-0.24 in, 3 = 0.25-0.49 in
mos_raw = ((mq >= qcat) & ((ms >= 50) | (mt > 0))).astype(np.float32)
mos_feat = np.column_stack([mq, mp, ms, mz, mt, mtmp, mp * ms / 100.0, mos_raw])
hw = np.nan_to_num(R(env('WEASD', 12, 0)) - R(env('WEASD', 6, 0))); hrrr_raw = (hw >= 25.4 * THR).astype(np.float32)
hrrr_feat = np.column_stack([lp(hw), hrrr_raw])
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
for per, Tm in (('BLIND 2022-2024', te), ('FINAL 2025', fin)):
    Rw.append(scores(clim, f'{per}: Climatology (station x month)', Tm))
    Rw.append(scores(mos_raw, f'{per}: NOAA GFS MOS 18Z day 2, raw', Tm, binary=True))
    Rw.append(scores(p_mos, f'{per}: NOAA GFS MOS 18Z day 2, rescaled', Tm))
    Rw.append(scores(hrrr_raw, f'{per}: NOAA HRRR 18Z day 2 snow water, raw', Tm, binary=True))
    Rw.append(scores(p_hrrr, f'{per}: NOAA HRRR 18Z day 2 snow water, rescaled', Tm))
    Rw.append(scores(P[0], f'{per}: Ours, station point only', Tm))
    Rw.append(scores(p_ours, f'{per}: Ours, multi-size Complexity', Tm))
    Rw.append(scores(p_both, f'{per}: NOAA MOS + ours', Tm))
df = pd.DataFrame(Rw); pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 70)
print(f'\n=== SNOW RACE, DAY 2 ({THR:.2f} in melted, with snow reported) ==='); print(df.to_string(index=False)); df.to_csv(f'saved/{TAG}_day2_scores.csv', index=False)
os.makedirs('saved', exist_ok=True)
np.savez(f'saved/{TAG}_day2.npz', date=np.array([x.toordinal() for x in days])[di], si=si, y=y, yr=yr, ok=ok, clim=clim, mos_raw=mos_raw, p_mos=p_mos, model_raw=hrrr_raw, p_model=p_hrrr, **{f'p{q}': P[q] for q in range(4)})
log('done')
