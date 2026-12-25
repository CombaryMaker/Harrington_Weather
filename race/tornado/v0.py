from feats import *; from lib import *; t0 = time.time()
NA = B['nado'][:, 1] / 100; S13 = B['d1_1300'][:, 0]; ok = ~np.isnan(NA[:, 0]) & ~np.isnan(S13[:, 0]) & (yr <= 2024); ids = np.nonzero(ok)[0]; live = np.array([gaussian_filter(grid(NA[a]), 1)[jj, ii] for a in ids]) > 5e-4; XN, XS = [], []
for a, l in zip(ids, live): XN.append(nado_feats([a])[0][l]); XS.append(spc_feats([a])[0][l])
XN, XS = np.concatenate(XN), np.concatenate(XS); print('rows', XN.shape, 'share live', live.mean(), 'events outside', Y[ids][~live].sum(), round(time.time() - t0), 's', flush=True); np.savez('f_dev.npz', ids=ids, live=live, XN=XN, XS=XS)
W = np.isin(yr[ids], (2023, 2024)); print('days', W.sum(), 'events', Y[ids][W].sum())
for nm, X in (('A: Nadocast layers', XN), ('B: + SPC earlier outlooks', np.concatenate([XN, XS], 1))):
    s = Race(ids, live, X); P, C = s.walk((2023, 2024)); print(nm, np.round(score(P, C, s, W), 4), [round(score(P, C, s, yr[ids] == q)[0], 4) for q in (2023, 2024)], round(time.time() - t0), 's', flush=True); np.savez(f'v0_{nm[0]}.npz', P=P, C=C)
C = np.zeros(s.Y.shape, bool); N_ = NA[ids]
for q in (2023, 2024): V = s.yi < q; C[s.yi == q] = N_[s.yi == q] >= cutoff(N_[V].ravel(), s.Y[V].ravel())
print('Nadocast alone', np.round(score(N_, C, s, W), 4), [round(score(N_, C, s, yr[ids] == q)[0], 4) for q in (2023, 2024)])
