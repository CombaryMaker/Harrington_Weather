from tl import *
S = B['d1_1300'][:, 0]; N0 = B['nado'][:, 0] / 100; NA = B['nado'][:, 1] / 100; w = np.isin(yr, (2022, 2023, 2024)) & ~np.isnan(N0[:, 0]) & ~np.isnan(S[:, 0]); print('days', w.sum(), 'events', Y[w].sum()); Ss = smooth(S, 1.0)
pre = (yr >= 2018) & (yr <= 2021) & ~np.isnan(S[:, 0]); fb = lambda ids: np.column_stack([logit(np.maximum(S[ids].ravel(), .002)), S[ids].ravel() > 0]); lc = np.log(CLIM)
def rows(ids, *A): return np.column_stack([a[ids].ravel() for a in A])
R = {'SPC 13Z as issued': S[w].ravel(), 'Nadocast 00Z as issued': N0[w].ravel(), 'Nadocast 00Z absolute': NA[w].ravel()}; y = Y[w].ravel(); c = CLIM[w].ravel(); yp = Y[pre].ravel()
A = lambda ids: np.column_stack([fb(ids), lc[ids].ravel()]); f = fit(A(pre), yp); R['SPC re-tuned (2018-2021)'] = f(A(w)); cut = {'SPC re-tuned (2018-2021)': cutoff(f(A(pre)), yp), 'SPC 13Z as issued': cutoff(S[pre].ravel(), yp)}
A2 = lambda ids: np.column_stack([logit(np.maximum(Ss[ids].ravel(), .001)), Ss[ids].ravel(), lc[ids].ravel()]); f = fit(A2(pre), yp); R['SPC smoothed, re-tuned'] = f(A2(w)); cut['SPC smoothed, re-tuned'] = cutoff(f(A2(pre)), yp)
e0 = ((c - y) ** 2).sum()
for k, p in R.items(): print(f'{k:28s} accuracy {1 - ((p - y) ** 2).sum() / e0:+.4f} ranking {roc_auc_score(y, p):.4f} warnings, best possible cut {max(csi(p >= q, y) for q in np.unique(np.quantile(p, np.linspace(.95, .9995, 60)))):.4f}', f'fixed cut {csi(p >= cut[k], y):.4f}' if k in cut else '')
