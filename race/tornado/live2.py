# version L: work years or final. Usage: python3 live2.py dev | final     Rules: 12 to 14. Michael Hugh Harrington. Patent Pending.
from ideas import *; B['nado'] = B['d1_1630'] = B['d2_1730'] = None; import tl; Z_ = None; import lib; from lib import *; import sys, pickle; t0 = time.time(); z = np.load('fl.npz'); ids, live = z['ids'], z['live']; X = np.memmap('fl_X.bin', np.float32, 'r', shape=tuple(z['shape'])); MODE = sys.argv[1]; TESTS = (2023, 2024) if MODE == 'dev' else (2025, 2026)
def codes(M, rows, y):
    """every column as one of 62 steps (edges from the years before 2023), 0 = missing; saves memory"""
    o = np.zeros((len(rows), M.shape[1]), np.uint8); E = []; sub = rows[y < 2023][::7]; S_ = np.asarray(M[sub])
    for c in range(M.shape[1]): v = S_[:, c]; v = v[~np.isnan(v)]; E.append(np.unique(np.quantile(v, np.linspace(0, 1, 63)[1:-1])) if len(v) else np.array([0.]))
    for a in range(0, len(rows), 100000):
        b = np.asarray(M[rows[a:a + 100000]])
        for c in range(M.shape[1]): o[a:a + 100000, c] = np.where(np.isnan(b[:, c]), 0, 1 + np.searchsorted(E[c], b[:, c], side='right'))
    return o, E
k = np.isin(yr[ids], [q for q in range(2019, max(TESTS) + 1)]); rows = np.repeat(k, live.sum(1)); rows = np.nonzero(rows)[0]; X, EDGE = codes(X, rows, np.repeat(yr[ids], live.sum(1))[rows]); ids, live = ids[k], live[k]; lib.PAR.update(learning_rate=.04, max_bin=64); print('rows', X.shape, flush=True)
D1 = np.nan_to_num(B['d1_1200'][:, 0]); H1 = np.minimum(np.nan_to_num(B['d1_1200'][:, 1]), 1); S13 = B['d1_1300'][:, 0]; H13 = np.minimum(np.nan_to_num(B['d1_1300'][:, 1]), 1); lc = np.log(CLIM); c_ = np.column_stack; ex = lambda v: 1 / (1 + np.exp(-v)); alld = (yr >= 2019) & (yr <= max(TESTS)) & ~np.isnan(S13[:, 0]) & B['rep']
SE, HE, SS, HS = smooth(D1, 1.0), smooth(H1, 1.0), smooth(S13, 1.0), smooth(H13, 1.0); quiet = D1.max(1) == 0
early = lambda i: c_([logit(np.maximum(SE[i].ravel(), .001)), SE[i].ravel(), HE[i].ravel(), lc[i].ravel(), np.repeat(quiet[i], n)]); late = lambda i: c_([logit(np.maximum(SS[i].ravel(), .001)), SS[i].ravel(), HS[i].ravel(), lc[i].ravel()]); lat2 = lambda i: c_([logit(np.maximum(S13[i].ravel(), .002)), S13[i].ravel() > 0, H13[i].ravel(), lc[i].ravel()])
YY = Y; rd = np.repeat(np.arange(len(ids)), n).reshape(len(ids), n)[live]; yl = Y[ids][live].astype(np.float32); wk = day // 7; F = {}
def put(nm, P, cut): C = np.zeros(P.shape, bool); F[nm] = (P, C); [C.__setitem__(yr == q, P[yr == q] >= cut[q]) for q in TESTS]
def baseline(fe):
    """re-tuned on earlier years, every year from 2020 on; cut-off from the years before"""
    P = np.full(Y.shape, np.nan, np.float32)
    def ft(V): i = np.nonzero(V)[0]; t = (np.arange(len(i))[:, None] + np.arange(n)[None]).ravel() % 3 == 0; return fit(np.concatenate([fe(i[k:k + 200])[t[k * n:(k + 200) * n]].astype(np.float32) for k in range(0, len(i), 200)]), Y[V].ravel()[t])      # every third point, to fit in memory
    def pr(f, T): i = np.nonzero(T)[0]; P[T] = np.concatenate([f(fe(i[k:k + 200])) for k in range(0, len(i), 200)]).reshape(-1, n)
    for q in range(2020, max(TESTS) + 1): pr(ft(alld & (yr < q)), alld & (yr == q))
    pr(ft(alld & (yr == 2020)), alld & (yr == 2019)); return P
E0 = baseline(early); cutf = lambda P: {q: cutoff(P[alld & (yr < q)].ravel(), Y[alld & (yr < q)].ravel()) for q in TESTS}
def ours(cols, pars, rounds):
    """trees on top of the early outlook re-tuned; earlier years forecast without their own weeks"""
    Xc = X if cols is None else X[:, cols]; D = lgb.Dataset(Xc, label=yl, init_score=logit(E0[ids])[live], params=lib.PAR, free_raw_data=True).construct(); yi = yr[ids]; w = wk[ids]; out = {}
    for par in pars:
        for q in TESTS:
            P = np.stack([logit(E0).astype(np.float32)] * len(rounds)); V = yi < q
            def go(tr, te):
                m = lgb.train({**lib.PAR, **par}, D.subset(np.nonzero(tr[rd])[0]), max(rounds)); l = live[te]; Xt = Xc[te[rd]]
                for j, r in enumerate(rounds): a = P[j][ids[te]]; a[l] += m.predict(Xt, raw_score=True, num_iteration=r); P[j][ids[te]] = a
                return m
            m = go(V, yi == q)
            for f in range(4): go(V & (w % 4 != f), V & (w % 4 == f))
            out[q] = out.get(q, 0) + P / len(pars)
    return out
def add(nm, L):
    P = np.full(Y.shape, np.nan, np.float32); cut = {}
    for q in TESTS: p = ex(L[q]); T = yr == q; P[T] = p[T]; V = alld & (yr < q); cut[q] = cutoff(p[V].ravel(), Y[V].ravel())
    put(nm, P, cut)
def report(pers):
    for per in pers:
        m = alld & np.isin(yr, per); y = Y[m]; c = CLIM[m]; e0 = ((c - y) ** 2).sum(1); w = day[m] // 7; uw = np.unique(w); wi = np.searchsorted(uw, w); rng = np.random.default_rng(0); D = [np.bincount(rng.integers(0, len(uw), len(uw)), minlength=len(uw))[wi] for _ in range(1000)]; S_ = {}; print(f'== any tornado, {per}: {m.sum()} days, {y.sum()} event points')
        for k in F: P, C = F[k][0][m], F[k][1][m]; h, u_ = (C & y).sum(1), (C | y).sum(1); e = ((P - y) ** 2).sum(1); S_[k] = (e, h, u_, 1 - e.sum() / e0.sum(), h.sum() / max(u_.sum(), 1)); print(f'  {k:46s} accuracy {S_[k][3]:+.4f} ranking {roc_auc_score(y.ravel(), P.ravel()):.4f} warnings {S_[k][4]:.4f} caught {h.sum() / y.sum():.3f} false alarms {1 - h.sum() / max(C.sum(), 1):.3f}', flush=True)
        sp = [k for k in F if '13 UTC' in k]; ba, bw = max(sp, key=lambda k: S_[k][3]), max(sp, key=lambda k: S_[k][4])
        for k in F:
            if k.startswith('OURS'): a = np.mean([((S_[ba][0] - S_[k][0]) * q).sum() > 0 for q in D]); b = np.mean([(S_[k][1] * q).sum() / (S_[k][2] * q).sum() > (S_[bw][1] * q).sum() / (S_[bw][2] * q).sum() for q in D]); print(f"    {k} minus SPC's best: accuracy {S_[k][3] - S_[ba][3]:+.4f} ({100 * a:.1f}%), warnings {S_[k][4] - S_[bw][4]:+.4f} ({100 * b:.1f}%)", flush=True)
put('SPC 06 UTC outlook, re-tuned (our start)', E0, cutf(E0)); s_ = np.where(np.isnan(S13), 0, S13); put('NOAA SPC 13 UTC, as issued', s_, cutf(s_)); a = baseline(lat2); put('NOAA SPC 13 UTC, re-tuned', a, cutf(a)); a = baseline(late); put('NOAA SPC 13 UTC, smoothed, re-tuned', a, cutf(a)); print('baselines', round(time.time() - t0), 's', flush=True)
P1, P2 = dict(seed=1), dict(seed=2, num_leaves=5, feature_fraction=.2); nf = X.shape[1]; NG = [c for c in range(nf) if not (nf - 59 + 32 <= c < nf - 59 + 39)]
if MODE == 'dev':
    for nm, cols in (('OURS L', None), ('OURS L, without global signals', NG)):
        o = ours(cols, [P1, P2], [60, 100, 200])
        for j, r in enumerate((60, 100, 200)): add(f'{nm}, {r} rounds', {q: o[q][j] for q in TESTS})
        print(nm, round(time.time() - t0), 's', flush=True); report([(2023, 2024), (2023,), (2024,)])
elif MODE == 'freeze':        # the version for the app: same recipe, learned on every year to 30 November 2026
    import joblib, sys; sys.path.insert(0, '/home/claude/harrington_weather/pipeline'); from plain_trees import pack; i = np.nonzero(alld)[0]; t = (np.arange(len(i))[:, None] + np.arange(n)[None]).ravel() % 3 == 0; V_ = np.concatenate([early(i[a:a + 200])[t[a * n:(a + 200) * n]].astype(np.float32) for a in range(0, len(i), 200)]); y_ = Y[alld].ravel()[t]; m_, s_ = V_.mean(0), V_.std(0) + 1e-6; Lr = LogisticRegression(C=1., max_iter=2000).fit((V_ - m_) / s_, y_)
    Xc = X[:, NG]; D = lgb.Dataset(Xc, label=yl, init_score=logit(E0[ids])[live], params=lib.PAR, free_raw_data=True).construct(); use = alld[ids][rd]; tr_ = [lgb.train({**lib.PAR, **p}, D.subset(np.nonzero(use)[0]), 200) for p in (P1, P2)]
    joblib.dump(dict(target='tornado', start=dict(mean=m_, std=s_, coef=Lr.coef_[0], b=float(Lr.intercept_[0])), trees=[pack(t_.model_to_string()) for t_ in tr_], edges=[EDGE[c] for c in NG], cols=np.array(NG), nf=nf, clim=np.log(np.load('clim.npy')).astype(np.float32), jj=jj, ii=ii, lat=B['lat'], lon=B['lon'], note='Version L, rules 13-15; learned 2019 to 30 Nov 2026'), 'tornado.joblib', compress=3)
    [t_.save_model(f'L_tree{q}.txt') for q, t_ in enumerate(tr_)]; print('frozen for the app', round(time.time() - t0), 's')
else:
    o = ours(NG, [P1, P2], [200]); add('OURS L', {q: o[q][0] for q in TESTS}); report([(2025,), (2026,)]); np.savez_compressed('final_L.npz', P=F['OURS L'][0][yr >= 2025].astype(np.float32), C=F['OURS L'][1][yr >= 2025], day=day[yr >= 2025])
