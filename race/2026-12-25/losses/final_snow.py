# Snow at 10 and 12 days: history, ocean and air cycles, moon, biomes. Rules: 18. Usage: python3 long2.py LEAD.  Michael Hugh Harrington. Patent Pending. Measured values only.
import sys, os, numpy as np, pandas as pd, datetime as dtm, warnings, time; warnings.filterwarnings('ignore'); t0 = time.time()
import lightgbm as lgb; from sklearn.linear_model import LogisticRegression; from sklearn.metrics import roc_auc_score
K = int(sys.argv[1]); c_ = np.column_stack; logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).astype(np.float32); L = lambda v: logit(np.clip(v, .004, .996))
ST = pd.read_csv('../rrfs/stations.csv'); NS = len(ST); z = np.load('../wx_long/saved/snow_d5.npz'); date, si, y, yr, clim = (z[k] for k in ('date', 'si', 'y', 'yr', 'clim')); w = yr >= 2016; date, si, y, yr, clim = (a[w] for a in (date, si, y, yr, clim))
UD, PX = np.unique(date, return_inverse=True); cal = [dtm.date.fromordinal(int(d)) for d in UD]; mon = np.array([d.month for d in cal])[PX]; k_ = np.isin(mon, (10, 11, 12, 1, 2, 3, 4)); date, si, y, yr, clim = (a[k_] for a in (date, si, y, yr, clim)); UD, PX = np.unique(date, return_inverse=True); cal = [dtm.date.fromordinal(int(d)) for d in UD]; mon = np.array([d.month for d in cal])[PX]
y = y.astype(bool); lc = np.log(clim + 1e-4).astype(np.float32); clim = clim.astype(float)
def ec(l, shift=0):
    q = np.load(f'lfeat_{l}.npz'); m = {int(d): i for i, d in enumerate(q['date'])}; ix = np.array([m.get(int(d) + shift, -1) for d in UD])[PX]; X = np.full((len(y), q['F'].shape[2]), np.nan, np.float32); g = ix >= 0; X[g] = q['F'][ix[g], si[g]]; return X
E = ec(K); have = ~np.isnan(E[:, 0]); date, si, y, yr, clim, lc, mon, E = (a[have] for a in (date, si, y, yr, clim, lc, mon, E)); UD, PX = np.unique(date, return_inverse=True); cal = [dtm.date.fromordinal(int(d)) for d in UD]
from scipy.stats import norm
def gefs(l, shift=0):
    """NOAA's ensemble, run issued l - 1 days before the evening d + shift: 5 fields x 4 sizes"""
    A = np.full((len(UD), NS, 20), np.nan, np.float32)
    for i, d in enumerate(cal):
        f = f'gefs/{d + dtm.timedelta(days=shift) - dtm.timedelta(days=l - 1):%Y%m%d}.npy'
        if l <= 16 and os.path.exists(f): A[i] = np.load(f)[l - 1].reshape(20, NS).T
    A = A[PX, si]; A[:, [0, 1, 2, 3, 12, 13, 14, 15]] = np.log1p(np.maximum(A[:, [0, 1, 2, 3, 12, 13, 14, 15]], 0)); A[:, 4:8] -= 273.15; return A
G0 = gefs(K); hasG = ~np.isnan(G0[:, 0]); mt = np.isnan(E[:, 6]); print('evenings without ECMWF temperature', len(np.unique(date[mt])), 'of', len(UD), '; filled from GEFS', len(np.unique(date[mt & hasG])))
def fill(E):
    for q in range(6):
        g = min(q, 3); m = np.isnan(E[:, 7 * q + 6]) & hasG; t = G0[m, 4 + g]; E[m, 7 * q + 6] = t; E[m, 7 * q + 3] = E[m, 7 * q + 1] * norm.cdf((1.0 - t) / np.maximum(G0[m, 16 + g], .5))
    return E
E = fill(E); keep = ~np.isnan(E[:, 6]); date, si, y, yr, clim, lc, mon, E, G0, hasG = (a[keep] for a in (date, si, y, yr, clim, lc, mon, E, G0, hasG)); UD, PX = np.unique(date, return_inverse=True); cal = [dtm.date.fromordinal(int(d)) for d in UD]
SIDE = c_([ec(K - 1, -1), ec(K + 1, 1)]) if os.path.exists(f'lfeat_{K + 1}.npz') and os.path.exists('hist2.done') else None                # the evenings before and after, from the same run
LAG = ec(K + 2) if os.path.exists(f'lfeat_{K + 2}.npz') else None                                          # the run two days before, same evening (ladder)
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
def lin(q): b = 7 * q; t = E[:, b + 6]; return c_([L(E[:, b + 3]), L(E[:, b + 1]), E[:, b + 4], t, np.abs(t), np.maximum(t, 0) * L(E[:, b + 1])])
rg = np.digitize(ST.lat.values[si], [36, 41]) * 3 + np.digitize(ST.lon.values[si], [-105, -88])
def lr(X, V, T, C=0.5): X = np.nan_to_num(X); mu, sd = X[V].mean(0), X[V].std(0) + 1e-6; return LogisticRegression(C=C, max_iter=2000).fit((X[V] - mu) / sd, y[V]).predict_proba((X[T] - mu) / sd)[:, 1]
PAR = dict(objective='binary', learning_rate=0.03, num_leaves=8, min_data_in_leaf=1500, lambda_l2=50.0, feature_fraction=0.4, bagging_fraction=0.6, bagging_freq=1, max_bin=127, num_threads=2, verbosity=-1, seed=0)
def tree(X, seed=0):
    """walk forward; the fitting years are forecast without themselves. Offset: the linear forecast"""
    PAR['seed'] = seed; X = X.astype(np.float32); D = lgb.Dataset(X, label=y.astype(np.float32), params=PAR, free_raw_data=True).construct(); P = {}
    for Y in (2022, 2023, 2024, 2025):
        V = yr < Y; h = np.full(len(y), np.nan, np.float32)
        for v in range(4):                                 # four blocks of years
            r = V & (yr % 4 == v); h[r] = lgb.train(PAR, D.subset(np.nonzero(V & ~r)[0]), 200).predict(X[r])
        T = yr == Y; h[T] = lgb.train(PAR, D.subset(np.nonzero(V)[0]), 200).predict(X[T]); P[Y] = logit(h)
    return P
def csi(a, t): h = (a & t).sum(); return h / max(h + (a & ~t).sum() + (~a & t).sum(), 1)
def cutoff(p, t): c = np.unique(np.quantile(p, np.linspace(.5, .9995, 400))); return c[int(np.argmax([csi(p >= k, t) for k in c]))]
def walk(X, Ps=(), first=2016):
    p, a = np.full(len(y), np.nan), np.zeros(len(y), bool)
    for Y in (2022, 2023, 2024, 2025): V, T = (yr < Y) & (yr >= first), yr == Y; H = c_([X] + [P[Y][:, None] for P in Ps]); q = lr(H, V, V); p[T] = lr(H, V, T); a[T] = p[T] >= cutoff(q, y[V])
    return p, a
R = {}; T = (yr >= 2022) & (yr <= 2025); u, inv = np.unique(date[T], return_inverse=True); rng = np.random.default_rng(0); W = [np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u)) for _ in range(1000)]; e0 = np.bincount(inv, (clim[T] - y[T]) ** 2); out = []
print(f'== snow {K} days ahead, 2022-2024: {T.sum():,} station-evenings, {len(u)} evenings, {int(y[T].sum()):,} events; learning years from {yr.min()}, {round(time.time() - t0)} s', flush=True)
def gfx(G, q): t = np.nan_to_num(G[:, 4 + q]); return c_([G[:, q], L(G[:, 8 + q]), t, np.abs(t), np.maximum(t, 0) * G[:, q], G[:, 12 + q], G[:, 16 + q]])
G1, G2, Gb, Ga = gefs(K + 1), gefs(K + 2), gefs(K - 1, -1), gefs(K + 1, 1)
def both(X, Ps=()):
    """ECMWF side learned on all years, then joined with NOAA's ensemble on the years that have it"""
    p, a = np.full(len(y), np.nan), np.zeros(len(y), bool)
    for Y in (2022, 2023, 2024, 2025):
        V, T = yr < Y, yr == Y; H = c_([X] + [P[Y][:, None] for P in Ps]); h, gg = np.zeros(len(y)), np.zeros(len(y))
        for v in range(4): r = V & (yr % 4 == v); h[r] = lr(H, V & ~r, r)
        VG = V & hasG; h[T] = lr(H, V, T); wk_ = (PX // 7) % 2                      # NOAA side: too few years, so alternate weeks
        for v in (0, 1): r = VG & (wk_ == v); gg[r] = lr(GX, VG & ~r, r, 0.002)
        gg[T] = lr(GX, VG, T, 0.002); J = c_([logit(h), logit(gg), lc] + [P[Y][:, None] for P in Ps]); V2 = V & hasG; q = lr(J, V2, V2, 0.002); p[T] = lr(J, V2, T, 0.002); a[T] = p[T] >= cutoff(q, y[V2])
    return p, a
LAG1=ec(K+1); LAG2=ec(K+2); print('lag runs present %.3f %.3f'%(1-np.isnan(LAG1[:,0]).mean(),1-np.isnan(LAG2[:,0]).mean()))
GX = np.nan_to_num(c_([gfx(G0, q) for q in range(4)] + [gfx(G1, 1), gfx(G2, 1), gfx(Gb, 1), gfx(Ga, 1), lc]))
def few(A,q):
    b=7*q; A=np.where(np.isnan(A[:,[0]]),E,A); t=np.where(np.isnan(A[:,b+6]),E[:,b+6],A[:,b+6]); fr=np.where(np.isnan(A[:,b+3]),E[:,b+3],A[:,b+3])
    return c_([L(fr),L(A[:,b+1]),t,np.abs(t),np.maximum(t,0)*L(A[:,b+1])]) if 'snow'=='snow' else c_([L(A[:,b]),L(A[:,b+1]),L(A[:,b+2]),A[:,b+4]])
OPP=c_([lin(0),lc]); BIG=c_([few(E,0),few(E,3),few(LAG1,0),few(LAG1,3),few(LAG2,3),lc])
R['ECMWF re-tuned']=walk(OPP); R['Big ensemble, ECMWF runs only']=walk(BIG); 

np.savez_compressed(f'/home/claude/losses/final_snow_{K}.npz',date=date,si=si,y=y,yr=yr,clim=clim,ecmwf=R['ECMWF re-tuned'][0],ours=R['Big ensemble, ECMWF runs only'][0],ecmwf_warn=R['ECMWF re-tuned'][1],ours_warn=R['Big ensemble, ECMWF runs only'][1])
rg_=np.random.default_rng(0)
for nm,M in (('2022-2024',(yr>=2022)&(yr<=2024)),('2025',yr==2025),('2022-2025',yr>=2022)):
    uu,iv=np.unique(date[M]//7,return_inverse=True); J=rg_.integers(0,len(uu),(1000,len(uu))); f=lambda p:np.bincount(iv,(p[M]-y[M])**2); C=f(clim); e,o=f(R['ECMWF re-tuned'][0]),f(R['Big ensemble, ECMWF runs only'][0]); g=lambda q:(roc_auc_score(y[M],q[0][M]),csi(q[1][M],y[M])); r1,r2=g(R['Big ensemble, ECMWF runs only']),g(R['ECMWF re-tuned'])
    print('FINAL snow %d d %s events %d evenings %d | accuracy ours %.4f ECMWF %.4f ahead %.1f%% | ranking %.4f %.4f | warnings %.4f %.4f'%(K,nm,y[M].sum(),len(np.unique(date[M])),1-o.sum()/C.sum(),1-e.sum()/C.sum(),100*(o[J].sum(1)<e[J].sum(1)).mean(),r1[0],r2[0],r1[1],r2[1]),flush=True)
