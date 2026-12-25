from ideas import *; from lib import *; import lib; t0 = time.time(); lib.PAR.update(learning_rate=.04, max_bin=63)
z = np.load('f_dev.npz'); ids, live, XN, XS = (z[k] for k in ('ids', 'live', 'XN', 'XS')); XH = np.load('f_dev_h.npz')['XH']; XI = np.load('f_dev_i.npy'); W = np.isin(yr[ids], (2023, 2024)); base = logit(B['nado'][ids, 1] / 100); YY = Y[ids]; yi = yr[ids]
ex = lambda v: 1 / (1 + np.exp(-v)); acc = lambda P, m: 1 - ((P[m] - YY[m]) ** 2).sum() / ((CLIM[ids][m] - YY[m]) ** 2).sum()
def out_of_fold(s, q, rounds, par, wt=None):
    """forecast of year q, and of the earlier years without their own weeks"""
    V, T = s.yi < q, s.yi == q; P = np.full(s.Y.shape, np.nan, np.float32); P[T] = s.out(s.fit(V, rounds, par), T); f = s.fold(V, rounds, par); P[V] = f[V]; return P
SETS = {'all': [XN, XH, XI], 'rot+globe': [XN, XH, XI[:, 32:39]], 'all+SPC': [XN, XH, XI, XS]}; R = {}
for nm, X in SETS.items():
    s = Race(ids, live, np.concatenate(X, 1))
    for sd, par in ((1, dict(seed=1)), (2, dict(seed=2, num_leaves=5, feature_fraction=.2))): R[nm, sd] = {q: out_of_fold(s, q, 100, par) for q in (2023, 2024)}
    print(nm, [round(float(acc(np.where(yi[:, None] == 2023, R[nm, k][2023], R[nm, k][2024]), W)), 4) for k in (1, 2)], round(time.time() - t0), 's', flush=True)
import pickle; pickle.dump(R, open('v3.pkl', 'wb'))
def final(keys, mod=True, cap=None):
    P = np.full(YY.shape, np.nan); C = np.zeros(YY.shape, bool); ws = []
    for q in (2023, 2024):
        d = np.mean([logit(R[k][q]) for k in keys], 0) - base; d = np.clip(d, -cap, cap) if cap else d; V, T = yi < q, yi == q
        w = min((0, .25, .5, .75, 1, 1.25, 1.5), key=lambda w: ((ex(base[V] + w * d[V]) - YY[V]) ** 2).sum()) if mod else 1; ws.append(w); P[T] = ex(base[T] + w * d[T]); C[T] = P[T] >= cutoff(ex(base[V] + w * d[V]).ravel(), YY[V].ravel())
    class S_: pass
    s = S_(); s.Y = YY; s.ids = ids; return [round(float(v), 4) for v in score(P, C, s, W)], [round(float(acc(P, yi == q)), 4) for q in (2023, 2024)], ws
for nm, k in (('all, 2 seeds', [('all', 1), ('all', 2)]), ('all + globe, 4', [(a, b) for a in ('all', 'rot+globe') for b in (1, 2)]), ('B with SPC, 2', [('all+SPC', 1), ('all+SPC', 2)]), ('B 6', list(R))):
    for mod, cap in ((False, None), (True, None), (True, 1.0), (True, 0.6)): print(f'{nm:18s} modulator {mod} limit {cap}', *final(k, mod, cap))
