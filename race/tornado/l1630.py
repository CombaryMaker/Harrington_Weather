from tl import *
z = np.load('final_any.npz'); ids = z['ids']; yi = yr[ids]; S = B['d1_1630'][:, 0]; H = np.minimum(np.nan_to_num(B['d1_1630'][:, 1]), 1); ok = ~np.isnan(S[:, 0]); SS = smooth(S, 1.0); HS = smooth(H, 1.0); lc = np.log(CLIM); c_ = np.column_stack
X = lambda i: c_([logit(np.maximum(SS[i].ravel(), .001)), SS[i].ravel(), HS[i].ravel(), lc[i].ravel()])
for q in (2025, 2026):
    V = ok & (yr < q); m = (yi == q) & ok[ids]; T = ids[m]; y = Y[T]; f = fit(X(V), Y[V].ravel()); p = f(X(T)).reshape(y.shape); c = cutoff(f(X(V)), Y[V].ravel()); e0 = ((CLIM[T] - y) ** 2).sum(); a = lambda P: 1 - ((P - y) ** 2).sum() / e0; cr = cutoff(S[V].ravel(), Y[V].ravel())
    print(q, 'SPC 16:30 UTC re-tuned %.4f %.4f | as issued %.4f %.4f | ours A (before 13 UTC) %.4f %.4f' % (a(p), csi(p >= c, y), a(S[T]), csi(S[T] >= cr, y), a(z['P0'][m]), csi(z['C0'][m], y)))
