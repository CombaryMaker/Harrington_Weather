# Scores the 2- to 5-day forecasts against NOAA, and tries the ladder (our own earlier-issued forecasts as extra inputs).
# Michael Hugh Harrington. Patent Pending. Measured values only. Rules: RULES-DAYS-4-5-2026-12-22.txt
# Usage: python3 score_long.py <target> <lead>      writes scores/<target>_d<lead>.csv and fin/<target>_d<lead>.npz (final forecasts)
import sys, os, numpy as np, pandas as pd, time, datetime as dtm, warnings; warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
TG, K = sys.argv[1], int(sys.argv[2]); t0 = time.time(); c_ = np.column_stack
def logit(p): p = np.clip(np.asarray(p, np.float32), 1e-6, 1 - 1e-6); return np.log(p / (1 - p)).astype(np.float32)
ST = pd.read_csv('stations.csv'); NS = len(ST); O0 = dtm.date(2015, 1, 1).toordinal(); OD = dtm.date(2025, 12, 31).toordinal() - O0 + 1
def load(tg, k):
    f = f'saved/{tg}_d{k}.npz' if k >= 4 else f'../reltest/saved/{tg}_day{k}.npz'
    if not os.path.exists(f): return None
    z = np.load(f); return {a: z[a] for a in z.files}
Z = {k: load(TG, k) for k in range(2, 6)}; z = Z[K]
def grid(z):
    if z is None: return None
    G = np.full((OD + 10, NS), np.nan, np.float32); G[z['date'] - O0, z['si']] = np.mean([logit(z[f'p{q}']) for q in range(4)], 0); return G
G = {k: grid(v) for k, v in Z.items()}
date, si, y, yr, clim = z['date'] - O0, z['si'], z['y'].astype(bool), z['yr'], z['clim']; lc = np.log(clim + 1e-4); P = [z[f'p{q}'] for q in range(4)]
use = z['ok'].astype(bool) if 'ok' in z else np.ones(len(y), bool)
cx = c_([logit(p) for p in P] + [logit(P[q]) - logit(P[q + 1]) for q in range(3)] + [lc])
# ---------- neighbours: rings by distance (miles) and the upwind (west) half ----------
la, lo = np.radians(ST.lat.values), np.radians(ST.lon.values); dlo = lo - lo[:, None]
DM = 3959 * 2 * np.arcsin(np.sqrt(np.sin((la[:, None] - la) / 2) ** 2 + np.cos(la[:, None]) * np.cos(la) * np.sin(dlo / 2) ** 2)); BR = np.degrees(np.arctan2(np.sin(dlo) * np.cos(la), np.cos(la[:, None]) * np.sin(la) - np.sin(la[:, None]) * np.cos(la) * np.cos(dlo))) % 360
WS = (BR > 200) & (BR < 340); RING = {'near': (DM > 0) & (DM <= 130), 'far': (DM > 130) & (DM <= 300), 'west': (DM > 60) & (DM <= 350) & WS, 'east': (DM > 60) & (DM <= 350) & (BR > 20) & (BR < 160)}
def ring(g, m, how='mean'):
    W = m.astype(np.float32); ok = ~np.isnan(g)
    if how == 'mean': return np.where(ok @ W.T > 0, np.nan_to_num(g) @ W.T / np.maximum(ok.astype(np.float32) @ W.T, 1), np.nan)
    out = np.full(g.shape, np.nan, np.float32); f = np.where(ok, g, -99.0)
    for i in range(NS):
        j = np.nonzero(m[i])[0]
        if len(j): out[:, i] = f[:, j].max(1)
    return np.where(out < -90, np.nan, out)
def at(g, shift=0): return g[date + shift, si]
F = {}; own = G[K]; s = at(own)
for n in RING: F[f'own {n}'] = at(ring(own, RING[n]))
F['own near max'] = at(ring(own, RING['near'], 'max'))
if G.get(K + 1) is not None:                                                    # one day further ahead
    g = G[K + 1]; F['same evening, issued yesterday'] = at(g); F['same evening, issued yesterday, near'] = at(ring(g, RING['near'])); F['next evening, same run day'] = at(g, 1); F['next evening, west'] = at(ring(g, RING['west']), 1)
if G.get(K + 2) is not None: F['same evening, issued two days ago'] = at(G[K + 2])
if G.get(K - 1) is not None:                                                    # one day nearer, for the evening BEFORE: issued the same day
    g = G[K - 1]; F['evening before, same run day'] = at(g, -1); F['evening before, west'] = at(ring(g, RING['west']), -1); F['evening before, east'] = at(ring(g, RING['east']), -1)
if G.get(K - 2) is not None: F['two evenings before, west'] = at(ring(G[K - 2], RING['west']), -2)
LX = c_(list(F.values())).astype(np.float32); names = list(F); fill = np.where(np.isnan(LX), s[:, None], LX)
tr = (yr <= 2020); f1 = 2018 if K == 2 else 2015; fold = (np.where(yr == 2018, 2019, yr) if K == 2 else 2015 + (yr - 2015) // 2 * 2)
def fit(X, V): mu, sd = X[V].mean(0), X[V].std(0) + 1e-6; return LogisticRegression(C=0.5, max_iter=3000).fit((X[V] - mu) / sd, y[V]).predict_proba((X - mu) / sd)[:, 1]
def ladder_model(extra=None):
    X = c_([cx, LX, z['regime'] if 'regime' in z else np.zeros(len(y))] + ([] if extra is None else [extra, ST.elev.values[si]])).astype(np.float32); m = lambda V: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.04, max_leaf_nodes=16, min_samples_leaf=400, l2_regularization=5.0, random_state=0).fit(X[V], y[V])
    p = np.zeros(len(y))
    for v in np.unique(fold[tr]): r = tr & (fold == v); p[r] = m(tr & (fold != v)).predict_proba(X[r])[:, 1]
    p[~tr] = m(tr).predict_proba(X[~tr])[:, 1]; return logit(p)
hl = ladder_model(); nb = [i for i, n in enumerate(names) if n.startswith('own')]; lag = [i for i, n in enumerate(names) if n.startswith('same evening')]
VAR = {'pass 1 (day-3 method)': cx, 'neighbours': c_([cx, fill[:, nb]]), 'ladder': c_([cx, fill]), 'ladder model': c_([cx, hl]), 'ladder model + ladder': c_([cx, fill, hl])}
if lag: VAR['same evening, earlier issues'] = c_([cx, fill[:, lag]])
if TG in ('cold', 'heat', 'humid'):                                             # pass 2, step d
    import memory; MX = memory.features(TG, K, date, si); hm = ladder_model(MX); mf = np.where(np.isnan(MX), np.nanmean(MX, 0), MX)
    VAR['ladder + station memory'] = c_([cx, fill, hm]); VAR['ladder + station memory, all'] = c_([cx, fill, hm, mf])
def bs(p, T): return 1 - np.mean((p[T] - y[T]) ** 2) / np.mean((clim[T] - y[T]) ** 2)
v21 = (yr == 2021) & use; pick = {n: bs(fit(X, tr & use), v21) for n, X in VAR.items()}; best = max(pick, key=pick.get)
print(f'{TG} day {K}: choice on 2021, fitted on the learn years:', {n: round(v, 4) for n, v in pick.items()}, '->', best, flush=True)
def csi(w, t): h = (w & t).sum(); return h / max(h + (w & ~t).sum() + (~w & t).sum(), 1)
def yearly(X, ok):
    p, w = np.full(len(y), np.nan), np.zeros(len(y), bool)
    for Y in range(2022, 2026):
        V = ok & (yr < Y) & (yr >= max(Y - 2, 2021)); T = yr == Y
        if y[V].sum() < 20: continue
        f = fit(X, V); q = f[V]; c = np.unique(np.quantile(q, np.linspace(0.5, 0.9999, 500))); th = c[int(np.argmax([csi(q >= a, y[V]) for a in c]))]; p[T] = f[T]; w[T] = f[T] >= th
    return p, w
out = []; R = {n: yearly(X, use) for n, X in VAR.items()}
def rows(tab, ok, methods):
    for per, T in (('2022-2024', ok & (yr >= 2022) & (yr <= 2024)), ('2025', ok & (yr == 2025))):
        for n, (p, w) in methods.items():
            T_ = T & ~np.isnan(p); t = y[T_]
            if t.sum() < 5: continue
            h, f, m = (w[T_] & t).sum(), (w[T_] & ~t).sum(), (~w[T_] & t).sum(); out.append(dict(target=TG, lead=K, table=tab, period=per, method=n, rows=int(T_.sum()), events=int(t.sum()), AUC=roc_auc_score(t, p[T_]), Brier_skill=bs(p, T_), CSI=csi(w[T_], t), hit_rate=h / max(h + m, 1), false_alarm_ratio=f / max(h + f, 1), chosen=best))
def issued(r): r = np.asarray(r).astype(bool); return r.astype(float), r
if K >= 4: noaa = {'NOAA GFS as issued': issued(z['gfs_raw']), 'NOAA GFS re-tuned': yearly(z['gfs_x'], use)}
else: noaa = {'NOAA GFS MOS re-tuned': yearly(c_([logit(z['p_mos']), z['mos_raw']]), use), ('NOAA HRRR' if K == 2 else 'NOAA GFS') + ' re-tuned': yearly(logit(z['p_model'])[:, None], use)}
ours = {('Ours: ' + n): v for n, v in R.items()}; rows('all nights', use, {**noaa, **ours})
if K >= 4:
    import guidlib
    for m, nm in (('MEX', 'NOAA extended MOS'), ('NBE', 'NOAA National Blend')):
        ok, X, raw = guidlib.feats(TG, m, K, z['date'], si); ok = ok & use
        if (ok & (yr >= 2022)).sum() < 1000: print('no', nm); continue
        d = {nm + ' re-tuned': yearly(X, ok)}
        if raw is not None: d[nm + ' as issued'] = issued(raw)
        rows('nights with ' + nm, ok & ~np.isnan(d[nm + ' re-tuned'][0]), {**d, **{'Ours: pass 1 (day-3 method)': R['pass 1 (day-3 method)'], 'Ours: ' + best: R[best]}})
elif K == 3 and 'nb' in z:
    ok = z['nb'].astype(bool) & use; rows('nights with NOAA National Blend', ok, {'NOAA National Blend re-tuned': yearly(logit(z['p_blend'])[:, None], ok), 'Ours: pass 1 (day-3 method)': R['pass 1 (day-3 method)'], 'Ours: ' + best: R[best]})
os.makedirs('scores', exist_ok=True); os.makedirs('fin', exist_ok=True); D = pd.DataFrame(out).round(4); D.to_csv(f'scores/{TG}_d{K}.csv', index=False)
np.savez(f'fin/{TG}_d{K}.npz', date=z['date'], si=si, y=y, yr=yr, clim=clim, use=use, best=R[best][0], base=R['pass 1 (day-3 method)'][0], names=np.array(names))
pd.set_option('display.width', 220); pd.set_option('display.max_colwidth', 60)
for (tb, per), d in D.groupby(['table', 'period'], sort=False): print(f'\n== {TG} day {K}, {per}, {tb}: {d.rows.max():,} rows, {d.events.max():,} events'); print(d[['method', 'Brier_skill', 'AUC', 'CSI', 'hit_rate', 'false_alarm_ratio']].to_string(index=False))
print('done', round(time.time() - t0), 's')
