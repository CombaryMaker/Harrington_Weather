# Snow at 10 and 12 days: history, ocean and air cycles, moon, biomes. Rules: 18. Usage: python3 long2.py LEAD.  Michael Hugh Harrington. Patent Pending. Measured values only.
import sys, os, numpy as np, pandas as pd, datetime as dtm, warnings, time; warnings.filterwarnings('ignore'); t0 = time.time()
import lightgbm as lgb; from sklearn.linear_model import LogisticRegression; from sklearn.metrics import roc_auc_score
K = int(sys.argv[1]); c_ = np.column_stack; logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).astype(np.float32); L = lambda v: logit(np.clip(v, .004, .996))
ST = pd.read_csv('../rrfs/stations.csv'); NS = len(ST); z = np.load('../wx_long/saved/cold_d5.npz'); date, si, y, yr, clim = (z[k] for k in ('date', 'si', 'y', 'yr', 'clim')); w = yr >= 2016; date, si, y, yr, clim = (a[w] for a in (date, si, y, yr, clim))
UD, PX = np.unique(date, return_inverse=True); cal = [dtm.date.fromordinal(int(d)) for d in UD]; mon = np.array([d.month for d in cal])[PX]; k_ = np.isin(mon, (10, 11, 12, 1, 2, 3, 4)); date, si, y, yr, clim = (a[k_] for a in (date, si, y, yr, clim)); UD, PX = np.unique(date, return_inverse=True); cal = [dtm.date.fromordinal(int(d)) for d in UD]; mon = np.array([d.month for d in cal])[PX]
y = y.astype(bool); lc = np.log(clim + 1e-4).astype(np.float32); clim = clim.astype(float)
from scipy.ndimage import uniform_filter
def build(l):
    """ECMWF's members at the stations, six sizes: shares with wind chill <= 10, 0, -10 F, mean and spread of wind chill, mean temperature, mean wind"""
    f_ = f'cfeat_{l}.npz'
    if not os.path.exists(f_):
        import glob; j_ = np.clip(np.round((ST.lat.values - 24) / .25).astype(int), 0, 104); i_ = np.clip(np.round((ST.lon.values + 126) / .25).astype(int), 0, 240); D, F = [], []
        for f in sorted(glob.glob(f'ensc/*_{l}.npz')):
            q = np.load(f); a = [q['n'][1] / 50., q['n'][2] / 50., q['n'][3] / 50., q['m'], q['s'], q['t'], q['v']]; F.append(np.concatenate([np.stack([(uniform_filter(np.asarray(v, np.float32), c, mode='nearest') if c > 1 else np.asarray(v, np.float32))[j_, i_] for v in a], 1) for c in (1, 3, 5, 9, 17, 33)], 1).astype(np.float32)); D.append(dtm.datetime.strptime(f.split('/')[1][:8], '%Y%m%d').date().toordinal())
        np.savez(f_, date=np.array(D), F=np.array(F))
    return np.load(f_)
def ec(l, shift=0):
    q = build(l); m = {int(d): i for i, d in enumerate(q['date'])}; F_ = q['F']; ix = np.array([m.get(int(d) + shift, -1) for d in UD])[PX]; X = np.full((len(y), F_.shape[2]), np.nan, np.float32); g = ix >= 0; X[g] = F_[ix[g], si[g]]; return X
E = ec(K); have = ~np.isnan(E[:, 0]); date, si, y, yr, clim, lc, mon, E = (a[have] for a in (date, si, y, yr, clim, lc, mon, E)); UD, PX = np.unique(date, return_inverse=True); cal = [dtm.date.fromordinal(int(d)) for d in UD]
from scipy.stats import norm
def gefs(l, shift=0):
    """NOAA's ensemble, run issued l - 1 days before the evening d + shift: 5 fields x 4 sizes"""
    A = np.full((len(UD), NS, 20), np.nan, np.float32)
    for i, d in enumerate(cal):
        f = f'gefs/{d + dtm.timedelta(days=shift) - dtm.timedelta(days=l - 1):%Y%m%d}.npy'
        if l <= 16 and os.path.exists(f): A[i] = np.load(f)[l - 1].reshape(20, NS).T
    A = A[PX, si]; A[:, [0, 1, 2, 3, 12, 13, 14, 15]] = np.log1p(np.maximum(A[:, [0, 1, 2, 3, 12, 13, 14, 15]], 0)); A[:, 4:8] -= 273.15; return A
G0 = gefs(K); hasG = ~np.isnan(G0[:, 0]); mt = np.isnan(E[:, 6]); 0 and print('evenings without ECMWF temperature', len(np.unique(date[mt])), 'of', len(UD), '; filled from GEFS', len(np.unique(date[mt & hasG])))
keep = ~np.isnan(E[:, 6]); date, si, y, yr, clim, lc, mon, E, G0, hasG = (a[keep] for a in (date, si, y, yr, clim, lc, mon, E, G0, hasG)); UD, PX = np.unique(date, return_inverse=True); cal = [dtm.date.fromordinal(int(d)) for d in UD]
SIDE = None if True else 0 if os.path.exists(f'lfeat_{K + 1}.npz') and os.path.exists('hist2.done') else None                # the evenings before and after, from the same run
LAG = None                                          # the run two days before, same evening (ladder)
def series(rows): return {d: v for d, v in rows}
def daily(f): return series((dtm.date(int(a[0]), int(a[1]), int(a[2])).toordinal(), float(a[3])) for a in (l.replace(',', ' ').split() for l in open(f)) if len(a) == 4 and a[0].isdigit())
def known(s, lag, n):
    """mean of the last n values known `lag` days before the run"""
    o = []
    for d in UD: R = int(d) - (K - 1) - lag; v = [s[R - q] for q in range(n) if R - q in s]; o.append(np.mean(v) if v else np.nan)
    return np.array(o, np.float32)[PX]
pna, nao = daily('idx/cdas_pna.csv'), daily('idx/cdas_nao.csv'); ao = daily('idx/norm.daily.ao.index.b500101.current.ascii'); M_ = {m: i + 1 for i, m in enumerate('JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC'.split())}; wk = {}
for l in open('idx/wk.txt'):
    a = l[:10].strip()
    if len(a) == 9 and a[2:5] in M_: v = l[10:].replace('-', ' -').split(); wk[dtm.date(int(a[5:]), M_[a[2:5]], int(a[:2])).toordinal()] = [float(v[q]) for q in (1, 3, 5, 7)]
ws = np.array(sorted(wk)); WV = np.array([wk[k] for k in ws]); r_ = np.searchsorted(ws, UD - (K - 1) - 7) - 1; NINO = WV[r_][PX].astype(np.float32)
rom = [l.split() for l in open('idx/romi.txt')]; r1, r2 = ({dtm.date(int(a[0]), int(a[1]), int(a[2])).toordinal(): float(a[q]) for a in rom} for q in (4, 5)); MJ = c_([known(r1, 7, 1), known(r2, 7, 1)]); MJ = c_([MJ, np.hypot(MJ[:, 0], MJ[:, 1])])
CYC = c_([NINO, known(pna, 2, 1), known(pna, 2, 10), known(nao, 2, 1), known(nao, 2, 10), known(ao, 2, 1), known(ao, 2, 10), MJ])
jd = UD + 1721424.5 + 1.125; ph = 2 * np.pi * (((jd - 2451550.09766) / 29.530588861) % 1); no = 2 * np.pi * (((jd - 2451545.0) / 27.321582) % 1); MOON = c_([np.cos(ph), np.sin(ph), np.cos(2 * ph), np.sin(2 * ph), np.cos(no), np.sin(no)])[PX].astype(np.float32)
BIO = np.load('biome.npz')['X'][si]; GEO = c_([lc, ST.elev.values[si], ST.lat.values[si], ST.lon.values[si], mon]).astype(np.float32); n7 = lambda q: 7 * q
def lin(q): b = 7 * q; return c_([L(E[:, b]), L(E[:, b + 1]), L(E[:, b + 2]), E[:, b + 3], E[:, b + 4], E[:, b + 3] / np.maximum(E[:, b + 4], 1), E[:, b + 5]])
rg = np.digitize(ST.lat.values[si], [36, 41]) * 3 + np.digitize(ST.lon.values[si], [-105, -88])
def lr(X, V, T, C=0.5): X = np.nan_to_num(X); mu, sd = X[V].mean(0), X[V].std(0) + 1e-6; return LogisticRegression(C=C, max_iter=2000).fit((X[V] - mu) / sd, y[V]).predict_proba((X[T] - mu) / sd)[:, 1]
PAR = dict(objective='binary', learning_rate=0.03, num_leaves=8, min_data_in_leaf=1500, lambda_l2=50.0, feature_fraction=0.4, bagging_fraction=0.6, bagging_freq=1, max_bin=127, num_threads=2, verbosity=-1, seed=0)
def tree(X, seed=0):
    """walk forward; the fitting years are forecast without themselves. Offset: the linear forecast"""
    PAR['seed'] = seed; X = X.astype(np.float32); D = lgb.Dataset(X, label=y.astype(np.float32), params=PAR, free_raw_data=True).construct(); P = {}
    for Y in (2022, 2023, 2024):
        V = yr < Y; h = np.full(len(y), np.nan, np.float32)
        for v in range(4):                                 # four blocks of years
            r = V & (yr % 4 == v); h[r] = lgb.train(PAR, D.subset(np.nonzero(V & ~r)[0]), 200).predict(X[r])
        T = yr == Y; h[T] = lgb.train(PAR, D.subset(np.nonzero(V)[0]), 200).predict(X[T]); P[Y] = logit(h)
    return P
def csi(a, t): h = (a & t).sum(); return h / max(h + (a & ~t).sum() + (~a & t).sum(), 1)
def cutoff(p, t): c = np.unique(np.quantile(p, np.linspace(.5, .9995, 400))); return c[int(np.argmax([csi(p >= k, t) for k in c]))]
def walk(X, Ps=(), first=2016):
    p, a = np.full(len(y), np.nan), np.zeros(len(y), bool)
    for Y in (2022, 2023, 2024): V, T = (yr < Y) & (yr >= first), yr == Y; H = c_([X] + [P[Y][:, None] for P in Ps]); q = lr(H, V, V); p[T] = lr(H, V, T); a[T] = p[T] >= cutoff(q, y[V])
    return p, a
R = {}; T = (yr >= 2022) & (yr <= 2024); u, inv = np.unique(date[T], return_inverse=True); rng = np.random.default_rng(0); W = [np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u)) for _ in range(1000)]; e0 = np.bincount(inv, (clim[T] - y[T]) ** 2); out = []
print(f'== cold {K} days ahead, 2022-2024: {T.sum():,} station-evenings, {len(u)} evenings, {int(y[T].sum()):,} events; learning years from {yr.min()}, {round(time.time() - t0)} s', flush=True)
def gfx(G, q): t = np.nan_to_num(G[:, 4 + q]); sd_ = np.maximum(np.nan_to_num(G[:, 16 + q]), .5); return c_([t, sd_, L(norm.cdf((-13 - t) / sd_)), L(norm.cdf((-18 - t) / sd_))])
G1, G2, Gb, Ga = gefs(K + 1), gefs(K + 2), gefs(K - 1, -1), gefs(K + 1, 1)
def both(X, Ps=()):
    """ECMWF side learned on all years, then joined with NOAA's ensemble on the years that have it"""
    p, a = np.full(len(y), np.nan), np.zeros(len(y), bool)
    for Y in (2022, 2023, 2024):
        V, T = yr < Y, yr == Y; H = c_([X] + [P[Y][:, None] for P in Ps]); h, gg = np.zeros(len(y)), np.zeros(len(y))
        for v in range(4): r = V & (yr % 4 == v); h[r] = lr(H, V & ~r, r)
        VG = V & hasG; h[T] = lr(H, V, T); wk_ = (PX // 7) % 2                      # NOAA side: too few years, so alternate weeks
        for v in (0, 1): r = VG & (wk_ == v); gg[r] = lr(GX, VG & ~r, r, 0.002)
        gg[T] = lr(GX, VG, T, 0.002); J = c_([logit(h), logit(gg), lc] + [P[Y][:, None] for P in Ps]); V2 = V & hasG; q = lr(J, V2, V2, 0.002); p[T] = lr(J, V2, T, 0.002); a[T] = p[T] >= cutoff(q, y[V2])
    return p, a
GX = np.nan_to_num(c_([gfx(G0, q) for q in range(4)] + [gfx(G1, 1), gfx(G2, 1), gfx(Gb, 1), gfx(Ga, 1), lc]))
def show(n, r):
    p, a = r; R[n] = p; e = np.bincount(inv, (p[T] - y[T]) ** 2); b = np.bincount(inv, (R['ECMWF re-tuned'][T] - y[T]) ** 2); by = [1 - np.sum((p[yr == Y] - y[yr == Y]) ** 2) / np.sum((clim[yr == Y] - y[yr == Y]) ** 2) for Y in (2022, 2023, 2024)]
    s = [1 - e.sum() / e0.sum(), roc_auc_score(y[T], p[T]), csi(a[T], y[T]), 100 * np.mean([((b - e) * q).sum() > 0 for q in W])]; out.append([K, n, *s, *by]); print(f'  {n:46s} {s[0]:+.4f}  {s[1]:.4f}  {s[2]:.4f} | ahead of ECMWF {s[3]:5.1f}% | by year', np.round(by, 4), f'{round(time.time() - t0)} s', flush=True); pd.DataFrame(out, columns='lead method accuracy ranking warnings ahead y2022 y2023 y2024'.split()).to_csv(f'scores_coldfair/cold_{K}.csv', index=False)
os.makedirs('scores_coldfair', exist_ok=True); show('ECMWF re-tuned', walk(c_([lin(0), lc]))); show('ECMWF re-tuned, learning from 2020 only', walk(c_([lin(0), lc]), first=2020))
show('NOAA GEFS re-tuned', walk(c_([gfx(G0, 0), lc]) if True else None, first=2020)) if hasG[yr >= 2021].all() else None
ALL = c_([lin(q) for q in range(6)] + [lc]); show('ours, ECMWF start only: six sizes', walk(ALL)); show('ours, both starts: six sizes', both(ALL)); X0 = c_([E, GEO]); P0 = tree(X0); show('ours, both starts: + tree', both(ALL, [P0]))
if SIDE is not None: X0 = c_([X0, SIDE]); P0 = tree(X0); show('+ the evenings before and after (ECMWF)', both(ALL, [P0]))
DOY = np.array([d.timetuple().tm_yday for d in cal])[PX]; NW = tree(c_([GEO, np.where(DOY > 200, DOY - 366, DOY)]), 1); show('CONTROL: no weather at all (place and date)', walk(lc[:, None], [NW]))
C1 = tree(X0, 1); show('CONTROL: + a second plain tree', both(ALL, [P0, C1])); 
Pb = tree(c_([X0, BIO]), 1); show('+ biomes', both(ALL, [P0, Pb]))
np.savez(f'scores_coldfair/cold_{K}.npz', date=date[T], si=si[T], y=y[T], clim=clim[T], **{k: v[T] for k, v in R.items()}); print('done')
