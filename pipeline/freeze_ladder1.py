# Harrington Weather - the last step and the yes/no cut-off of the 1-day snow and heavy-rain forecasts with the ladder, both on 2024-2025.
# Run once, by hand, in the folder of the day-1 test (see eval1.py). Patent Pending. Usage: python freeze_ladder1.py rain|snow
import sys, os, numpy as np, pandas as pd, datetime as dtm, joblib
sys.path.insert(0, '/home/claude/harrington_weather/pipeline'); from patch import live_fragments
from ladder_live import signal, cross, logit
from sklearn.linear_model import LogisticRegression; from sklearn.ensemble import HistGradientBoostingClassifier; from sklearn.metrics import roc_auc_score
c = sys.argv[1]; M = joblib.load(f'/home/claude/harrington_weather/models/{c}.joblib'); ST = pd.read_csv('stations.csv'); NS = len(ST); O0 = dtm.date(2015, 1, 1).toordinal(); OD = 4030
z2 = {a: v for a, v in np.load(f'../reltest/saved/{c}_day2.npz').items()}; z3 = {a: v for a, v in np.load(f'../reltest/saved/{c}_day3.npz').items()}; z4 = {a: v for a, v in np.load(f'../wx_long/saved/{c}_d4.npz').items()}
w = z2['yr'] >= 2024; date, si, y, yr, ok, clim = (z2[k][w] for k in ('date', 'si', 'y', 'yr', 'ok', 'clim')); y = y.astype(bool); ok = ok.astype(bool); u = np.unique(date); H = []; keep = []
for d in u:
    f = f'hrrr_{c}/{dtm.date.fromordinal(int(d)):%Y%m%d}.npy'
    if os.path.exists(f): H.append(np.load(f)); keep.append(d)
H = np.array(H, np.float32); km = {d: i for i, d in enumerate(keep)}; g_ = np.array([d in km for d in date]); date, si, y, yr, ok, clim = (a[g_] for a in (date, si, y, yr, ok, clim)); di = np.array([km[d] for d in date]); D = len(keep); N = len(di)
off = np.zeros(N, bool); mon = np.array([dtm.date.fromordinal(int(d)).month for d in keep])[di]
g = dict(np=np, pd=pd, dtm=dtm, os=os, LogisticRegression=LogisticRegression, HistGradientBoostingClassifier=HistGradientBoostingClassifier, roc_auc_score=lambda *a: 0.0, ST=ST, NS=NS, H=H, days=[dtm.date.fromordinal(int(d)) for d in keep], D=D, N=N, _M=M,
         log=lambda *a: None, logit=logit, SMOKE=False, di=di, si=si, yr=yr, mon=mon, tr=off, te=off, y=off)
g['clim'] = M['CLIM'][mon, si].astype(np.float32); g['lc'] = np.log(g['clim'] + 1e-4).astype(np.float32); pre, frag = live_fragments(c); exec(pre, g); exec(compile(frag, c, 'exec'), g)
P = [g['P'][q] for q in range(4)]; s = signal(P); X0 = cross(P, clim)
chk = M['check']; mu, sd, lr = M['ours']; p0 = lr.predict_proba((np.nan_to_num(np.asarray(g['cx'], np.float32)) - mu) / sd)[:, 1]
i = np.nonzero(chk['day'] == '2025-01-15')[0]; q = {int(a): b for a, b in zip(chk['sid'][i], chk['p'][i])}; r = np.nonzero(date == dtm.date(2025, 1, 15).toordinal())[0]; print(c, 'replay against the race, largest difference', max(abs(p0[k] - q[int(si[k])]) for k in r if int(si[k]) in q))
def grid(z): G = np.full((OD, NS), np.nan, np.float32); G[z['date'] - O0, z['si']] = signal([z[f'p{a}'] for a in range(4)]); return G
G2, G3 = grid(z2), grid(z3); t = date - O0; f = lambda v: np.where(np.isnan(v), s, v); la, lo = np.radians(ST.lat.values), np.radians(ST.lon.values)
dd = 3959 * 2 * np.arcsin(np.sqrt(np.clip(np.sin((la[:, None] - la) / 2) ** 2 + np.cos(la[:, None]) * np.cos(la) * np.sin((lo[:, None] - lo) / 2) ** 2, 0, 1))); W = ((dd > 0) & (dd <= 130)).astype(np.float32)
o_ = ~np.isnan(G2); nm = np.where(o_ @ W.T > 0, np.nan_to_num(G2) @ W.T / np.maximum(o_.astype(np.float32) @ W.T, 1), np.nan)
X1 = np.column_stack([X0, f(G2[t, si]), f(nm[t, si]), f(G3[t, si])])
def csi(a, b): h = (a & b).sum(); return h / max(h + (a & ~b).sum() + (~a & b).sum(), 1)
V = (yr >= 2024) & ok; m, d_ = X1[V].mean(0), X1[V].std(0) + 1e-6; lr = LogisticRegression(C=0.5, max_iter=3000).fit((X1[V] - m) / d_, y[V]); p = lr.predict_proba((X1 - m) / d_)[:, 1]
cand = np.unique(np.quantile(p[V], np.linspace(0.8, 0.9999, 400))); cut = float(cand[int(np.argmax([csi(p[V] >= k, y[V]) for k in cand]))]); a = p[V] >= cut
print(c, 'rows', int(V.sum()), 'cut-off', cut, 'hits', int((a & y[V]).sum()), 'false alarms', int((a & ~y[V]).sum()), 'misses', int((~a & y[V]).sum()))
joblib.dump(dict(last=(m, d_, lr), cut=cut, rows=int(V.sum()), hits=int((a & y[V]).sum()), fa=int((a & ~y[V]).sum()), miss=int((~a & y[V]).sum()), check=dict(date=date, si=si, p=p)), f'ladder1_{c}.joblib')
