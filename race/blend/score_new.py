# Ours against NOAA's National Blend, days 1 and 2. Rules: RULES-NATIONAL-BLEND-2026-12-24.txt. Michael Hugh Harrington. Patent Pending. Measured values only.
import sys, os, numpy as np, pandas as pd, datetime as dtm, warnings; warnings.filterwarnings('ignore')
from sklearn.linear_model import LogisticRegression; from sklearn.metrics import roc_auc_score
Z = np.load('nbs.npz'); F = [str(x) for x in Z['fields']]; O0 = dtm.date(2021, 1, 1).toordinal(); c_ = np.column_stack; sys.path.insert(0, '../wx5'); from wxcalc import heat_index, wind_chill
def csi(a, t): h = (a & t).sum(); return h / max(h + (a & ~t).sum() + (~a & t).sum(), 1)
def cutoff(p, t): c = np.unique(np.quantile(p, np.linspace(.2, .9999, 800))); return c[int(np.argmax([csi(p >= k, t) for k in c]))]
MONTHS = {'pm': (5, 6, 7, 8, 9), 'night': (10, 11, 12, 1, 2, 3, 4)}
def station(t, f, ST):
    """our day-1 forecasts of the station categories, with the days of the race calendar and its climatology"""
    z = np.load(f); mo = MONTHS[ST]; D = [d for d in (dtm.date(2015, 1, 1) + dtm.timedelta(k) for k in range(4018)) if d.month in mo and d <= dtm.date(2025, 12, 31)]; T = np.load('../wx5/truth.npz'); c = [dtm.date(2005, 1, 1) + dtm.timedelta(k) for k in range(3652)]
    with np.errstate(invalid='ignore'): ok, ev = {'heat': lambda: (T['n_pm_t'] >= 5, T['himax'] >= 100), 'humid': lambda: (T['n_pm_t'] >= 5, T['tdmax'] >= 70), 'thunder': lambda: (T['n_pm'] >= 5, T['ts'] > 0), 'cold': lambda: (T['n_ng'] >= 5, T['wcmin'] <= 0), 'ice': lambda: (T['n_ev'] >= 5, T['fz'] > 0)}[t]()
    cm = np.array([d.month for d in c]); ok, ev = ok[:3652], ev[:3652] & ok[:3652]; num, den = np.zeros((13, 384)), np.zeros((13, 384))
    for m in mo: num[m], den[m] = ev[cm == m].sum(0), ok[cm == m].sum(0)
    a = num.sum(1) / np.maximum(den.sum(1), 1); CL = (num + 20 * a[:, None]) / (den + 20); NEW = f'../multi/{t}_best.npz'; z = np.load(NEW) if os.path.exists(NEW) else z; print(t, 'new version' if os.path.exists(NEW) else 'older version'); date = np.array([d.toordinal() for d in D])[z['di']]; mon = np.array([d.month for d in D])[z['di']]; w = (z['yr'] >= 2021) & z['ok'].astype(bool); return date[w], z['si'][w], z['y'][w].astype(bool), z['yr'][w], CL[mon, z['si']][w], z['p'][w]
def world(f):
    z = np.load(f); w = z['yr'] >= 2021; return tuple(z[k][w] for k in ('date', 'si')) + (z['y'][w].astype(bool), z['yr'][w], z['clim'][w].astype(float), z['best'][w])
def blend(kind, t, date, si):
    X = Z[kind][date - O0, si]; g = lambda n, q: X[:, q, F.index(n)]; n0 = np.nan_to_num; lp = lambda a: np.log1p(np.maximum(a, 0)); mx = lambda n, qs: np.nanmax(np.stack([g(n, q) for q in qs]), 0); mn = lambda n, qs: np.nanmin(np.stack([g(n, q) for q in qs]), 0)
    if t == 'rain': q = g('q06', 2); p = g('p06', 2); ok = ~np.isnan(q) & ~np.isnan(p); return ok, c_([lp(q), p, (q >= 50) * 1., mx('t03', (1, 2)), np.fmax(g('t06_1', 2), g('t06_2', 2))]), None, q >= 50, p / 100
    if t == 'snow':
        q, p, s, sn = g('q06', 2), g('p06', 2), g('s06', 2), mx('psn', (0, 1, 2)); ok = ~np.isnan(q) & ~np.isnan(p); return ok, c_([lp(q), p, sn, lp(s), p * n0(sn) / 100, lp(q) * n0(sn) / 100, g('tmp', 2), (q >= 10) & (n0(sn) >= 50)]), None, (q >= 10) & (n0(sn) >= 50), p / 100 * n0(sn) / 100
    if t == 'ice':
        p, z, i = g('p06', 2), mx('pzr', (0, 1, 2)), g('i06', 2); ok = ~np.isnan(p) & ~np.isnan(z); return ok, c_([p, z, p * z / 100, lp(i), n0(i) > 0, mx('ppl', (0, 1, 2)), mn('tmp', (0, 1, 2)), lp(g('q06', 2))]), None, n0(i) > 0, p / 100 * z / 100
    if t == 'cold':
        w = np.nanmin(np.stack([wind_chill(g('tmp', q), g('wsp', q) * 1.15078) for q in (0, 1, 2, 3)]), 0); m = mn('tmp', (0, 1, 2, 3)); ok = ~np.isnan(w); return ok, c_([w, np.maximum(w, 0), m, g('tsd', 3), g('wsp', 3), g('txn', 4)]), None, w <= 0, None
    if t == 'heat':
        h = np.nanmax(np.stack([heat_index(g('tmp', q), g('dpt', q)) for q in (0, 1, 2)]), 0); ok = ~np.isnan(h); return ok, c_([h, np.maximum(h - 100, 0), mx('tmp', (0, 1, 2)), mx('dpt', (0, 1, 2)), g('tsd', 1), g('dsd', 1), g('txn', 2)]), None, h >= 100, None
    if t == 'humid': d = mx('dpt', (0, 1, 2)); ok = ~np.isnan(d); return ok, c_([d, np.maximum(d - 70, 0), mn('dpt', (0, 1, 2)), g('dpt', 0), g('dsd', 1), mx('tmp', (0, 1, 2)), g('p06', 2)]), None, d >= 70, None
    if t == 'thunder': a = mx('t03', (1, 2)); b = np.fmax(mx('t06_1', (0, 1, 2)), mx('t06_2', (0, 1, 2))); ok = ~np.isnan(a) | ~np.isnan(b); return ok, c_([a, b, g('t03', 0), g('t03', 1), g('t03', 2), g('p06', 2), lp(g('q06', 2)), mx('dpt', (0, 1, 2))]), None, np.fmax(a, b) >= 50, np.fmax(a, b) / 100
R = [('Heavy rain', 1, 'rain', 'ev', lambda: world('../world/scores_multi/rain_1.npz')), ('Snow', 1, 'snow', 'ev', lambda: world('../world/scores_ingfreeze/snow_1.npz')), ('Freezing rain', 1, 'ice', 'ev', lambda: station('ice', '../front/front_ice.npz', 'night')),
     ('Dangerous cold', 1, 'cold', 'ev', lambda: station('cold', '../wx5/improve1_cold.npz', 'night')), ('Heat', 1, 'heat', 'pm', lambda: station('heat', '../wx5/improve1_heat.npz', 'pm')), ('Humidity', 1, 'humid', 'pm', lambda: station('humid', '../wx5/improve1_humid.npz', 'pm')), ('Thunderstorms', 1, 'thunder', 'pm', lambda: station('thunder', '../wx5/improve1_thunder.npz', 'pm')),
     ('Heavy rain', 2, 'rain', 'd2', lambda: world('../world/scores_grow25/rain_2.npz')), ('Snow', 2, 'snow', 'd2', lambda: world('../world/scores_final/snow_2.npz'))]
out, won, tot, loss = [], 0, 0, []
for nm, k, t, kind, get in R:
    date, si, y, yr, clim, p = get(); ok, X, _, call, raw = blend(kind, t, date, si); X = np.nan_to_num(X.astype(float)); use = ok & (clim > 0); q, a = np.full(len(y), np.nan), np.zeros(len(y), bool); oa = np.zeros(len(y), bool)
    for Y in range(2022, 2026):
        V, T = use & (yr < Y), use & (yr == Y)
        if not T.any() or y[V].sum() < 20: continue
        m, s = X[V].mean(0), X[V].std(0) + 1e-6; L = LogisticRegression(C=.5, max_iter=3000).fit((X[V] - m) / s, y[V]); q[T] = L.predict_proba((X[T] - m) / s)[:, 1]; a[T] = q[T] >= cutoff(L.predict_proba((X[V] - m) / s)[:, 1], y[V])
        Vo = use & (yr < Y) & ~np.isnan(p); oa[T] = p[T] >= cutoff(p[Vo], y[Vo]) if y[Vo].sum() >= 20 else p[T] >= .3
    for per, W in (('2022-2024', (yr >= 2022) & (yr <= 2024)), ('2025', yr == 2025)):
        T = W & use & ~np.isnan(p) & ~np.isnan(q)
        if y[T].sum() < 10: print(nm, k, per, 'too few'); continue
        b = lambda v: 1 - np.mean((v[T] - y[T]) ** 2) / np.mean((clim[T] - y[T]) ** 2); o = [b(p), roc_auc_score(y[T], p[T]), csi(oa[T], y[T])]; r = [b(q), roc_auc_score(y[T], q[T]), csi(a[T], y[T])]; i = [b(raw) if raw is not None and np.isfinite(raw[T]).all() else np.nan, roc_auc_score(y[T], raw[T]) if raw is not None and np.isfinite(raw[T]).all() else np.nan, csi(call[T].astype(bool), y[T])]; e = [np.nanmax([r[j], i[j]]) for j in range(3)]
        u, inv = np.unique(date[T], return_inverse=True); g_ = np.bincount(inv, (q[T] - y[T]) ** 2 - (p[T] - y[T]) ** 2); rng = np.random.default_rng(0); pr = 100 * np.mean([(g_ * np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))).sum() > 0 for _ in range(1000)])
        w = [o[j] > e[j] for j in range(3)]; won += sum(w); tot += 3; out.append([nm, k, per, len(u), int(T.sum()), int(y[T].sum()), *o, *r, *i, pr]); print(f'{nm:15s} day {k} {per:9s} {len(u):4d} days {int(y[T].sum()):6d} events | ours {o[0]:.4f} {o[1]:.4f} {o[2]:.4f} | Blend best {e[0]:.4f} {e[1]:.4f} {e[2]:.4f} | ' + ' '.join('win ' if v else 'LOSS' for v in w) + f' | ahead {pr:.0f}%  (as issued {i[0]:.3f} {i[1]:.3f} {i[2]:.3f})', flush=True)
print('OURS AHEAD IN', won, 'OF', tot); pd.DataFrame(out, columns='category day period days rows events ours_acc ours_rank ours_warn blend_acc blend_rank blend_warn issued_acc issued_rank issued_warn sure'.split()).to_csv('national_blend_days_1_2_new.csv', index=False)
