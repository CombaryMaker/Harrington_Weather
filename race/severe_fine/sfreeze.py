# the app's hail and wind models: the frozen recipe of version B (rules 7-10), learned on every year from 2019 to 30 November 2026. Usage: python3 sfreeze.py hail|sighail|wind -> app_<target>.joblib, app_<target>_tree?.txt. Michael Hugh Harrington. Patent Pending.
import sys; k = sys.argv[1]; sys.argv = ['x', 'final', k, '300']; exec(open('srace.py').read().split("if __name__ == '__main__':")[0]); import joblib; sys.path.insert(0, '/home/claude/harrington_weather/pipeline'); from plain_trees import pack
w = 'hail' if 'hail' in k else 'wind'; Y = S['y_' + k]; lc = np.log(CLS[k][np.minimum(doy, 366) - 1]); e0, h0 = np.nan_to_num(S[w + '_d1_1200'][:, 0]), np.minimum(np.nan_to_num(S[w + '_d1_1200'][:, 1]), 1); SE, HE = smooth(e0, 1.), smooth(h0, 1.); ok = (yr >= 2019) & (yr < FY) & ~np.isnan(S[w + '_d1_1300'][:, 0, 0]) & rep
early = lambda i: c_([logit(np.maximum(SE[i].ravel(), .001)), SE[i].ravel(), HE[i].ravel(), lc[i].ravel(), np.repeat(QUIET[i], n)])
def ft(V):
    i = np.nonzero(V)[0]; t = (np.arange(len(i))[:, None] + np.arange(n)[None]).ravel() % 3 == 0; X_ = np.concatenate([early(i[a:a + 200])[t[a * n:(a + 200) * n]].astype(np.float32) for a in range(0, len(i), 200)]); m, s = X_.mean(0), X_.std(0) + 1e-6; L = LogisticRegression(C=1., max_iter=2000).fit((X_ - m) / s, Y[V].ravel()[t]); return dict(mean=m, std=s, coef=L.coef_[0], b=float(L.intercept_[0]))
ap = lambda L, i: ((early(i) - L['mean']) / L['std'] @ L['coef'] + L['b']).reshape(-1, n)
Z = np.zeros(Y.shape, np.float32)                       # the start of every learning day comes from other years, as in the test
for q in range(2019, 2027):
    L = ft(ok & (yr < q)) if q > 2019 else ft(ok & (yr == 2020)); i = np.nonzero(ok & (yr == q))[0]
    for a in range(0, len(i), 200): Z[i[a:a + 200]] = ap(L, i[a:a + 200])
Lf = ft(ok); D.set_label(Y[ids][live].astype(np.float32)[thin]); D.set_init_score(Z[ids][live][thin]); s = D.subset(np.nonzero(ok[ids][rd[thin]])[0]); T = [lgb.train({**PAR, **p}, s, 300) for p in (dict(seed=1), dict(seed=2, num_leaves=5, feature_fraction=.2))]
[t.save_model(f'app_{k}_tree{q}.txt') for q, t in enumerate(T)]; joblib.dump(dict(target=k, start=Lf, trees=[pack(t.model_to_string()) for t in T], edges=EDGE), f'app_{k}.joblib', compress=3); print(k, 'frozen for the app', round(time.time() - t0), 's')
