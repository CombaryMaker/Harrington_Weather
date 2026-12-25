from hfeats import *; from lib import *; import hfeats, os; t0 = time.time()
z = np.load('f_dev.npz'); ids, live, XN, XS = (z[k] for k in ('ids', 'live', 'XN', 'XS')); XH = []; k = 0; have = np.zeros(len(ids), bool)
for q, (a, l) in enumerate(zip(ids, live)):
    f = f'h40/{dtm.date.fromordinal(int(day[a])):%Y%m%d}.npz'
    if os.path.exists(f): XH.append(hrrr_feats(a)[l]); have[q] = True
    else: XH.append(np.full((l.sum(), 59), np.nan, np.float32))
XH = np.concatenate(XH); print('days with storm models', have.sum(), 'of', len(ids), XH.shape, round(time.time() - t0), 's', flush=True); np.savez('f_dev_h.npz', XH=XH, have=have); W = np.isin(yr[ids], (2023, 2024)); H2 = {}
for nm, X, r in (('A nadocast+rotation, 200', np.concatenate([XN, XH], 1), 200), ('A nadocast+rotation, 400', None, 400), ('B +SPC earlier, 200', np.concatenate([XN, XH, XS], 1), 200)):
    if X is not None: s = Race(ids, live, X)
    P, C = s.walk((2023, 2024), r); print(nm, np.round(score(P, C, s, W), 4), [round(float(score(P, C, s, yr[ids] == q)[0]), 4) for q in (2023, 2024)], round(time.time() - t0), 's', flush=True); np.savez(f'v1_{nm[0]}{r}.npz', P=P, C=C)
    if r == 200 and nm[0] == 'A': m = s.fit(s.yi <= 2024, 200); g = m.feature_importance('gain'); from feats import *; names = ['N%d' % i for i in range(44)] + hfeats.HN; print([(names[i], int(100 * g[i] / g.sum())) for i in np.argsort(-g)[:14]])
