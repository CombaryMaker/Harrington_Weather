# the severe hail and wind race. Usage: python3 srace.py dev | final TARGETS     Rules: RULES-SEVERE-2026-12-25.txt. Michael Hugh Harrington. Patent Pending. Measured values only.
import sys, os, time; exec(open('sfeats.py').read().split("if __name__ ==")[0].replace('os.path.abspath(__file__)', "os.path.abspath('sfeats.py')")); import lightgbm as lgb; t0 = time.time(); MODE, TG = sys.argv[1], sys.argv[2].split(','); FY = 2025 if MODE == 'dev' else 2027
z = np.load('sf.npz'); ids, live, parts = z['ids'], z['live'], z['parts']; M = np.memmap('sf_X.bin', np.float32, 'r', shape=tuple(z['shape'])); keep = yr[ids] < FY; rk = np.repeat(keep, live.sum(1)); ids, live = ids[keep], live[keep]; rows = np.nonzero(rk)[0]; rd = np.repeat(np.arange(len(ids)), n).reshape(len(ids), n)[live]; pt = np.broadcast_to(np.arange(n), live.shape)[live]; NC = M.shape[1]; ry = yr[ids][rd]
def codes():
    """every column as one of 62 steps (edges from the years before 2023), 0 = missing"""
    o = np.zeros((len(rows), NC), np.uint8); S_ = np.asarray(M[rows[ry < 2023][::9]]); E = []
    for c in range(NC): v = S_[:, c]; v = v[~np.isnan(v)]; E.append(np.unique(np.quantile(v, np.linspace(0, 1, 63)[1:-1])) if len(v) else np.array([0.]))
    for a in range(0, len(rows), 100000):
        b = np.asarray(M[rows[a:a + 100000]])
        for c in range(NC): o[a:a + 100000, c] = np.where(np.isnan(b[:, c]), 0, 1 + np.searchsorted(E[c], b[:, c], side='right'))
    return o, E
X, EDGE = codes(); thin = np.nonzero((jj[pt] + ii[pt]) % 2 == 0)[0]                 # learning on every second point (checkerboard)
PAR = dict(objective='binary', learning_rate=.04, num_leaves=8, min_data_in_leaf=800, lambda_l2=100., feature_fraction=.3, bagging_fraction=.6, bagging_freq=1, max_bin=64, num_threads=2, verbosity=-1, seed=1, feature_pre_filter=False); D = lgb.Dataset(X[thin], label=np.zeros(len(thin)), params=PAR, free_raw_data=True).construct(); print('rows', X.shape, 'learning', len(thin), round(time.time() - t0), 's', flush=True)
TESTS = (2023, 2024) if MODE == 'dev' else (2025, 2026); ROUNDS = (100, 200, 300) if MODE == 'dev' else (int(sys.argv[3]),); wk = day // 7; ex = lambda v: 1 / (1 + np.exp(-v)); c_ = np.column_stack; F = {}; HOLD = {}; KEEP = {}
rep = S['rep']
def own_cell(k, Y, C0, ok, T_):
    """rule 1, second question: a report in the point's own 24-mile cell. Every row alike: its chance re-tuned to this question on earlier years, cut-off from earlier years"""
    Q = S['q_' + k]
    for q in T_:
        V, T = ok & (yr < q) & (yr >= 2020), ok & (yr == q); cq = fit(np.log(C0[V]).ravel()[::3, None], Q[V].ravel()[::3])(np.log(C0[T]).ravel()[:, None]); y = Q[T]; e0 = ((cq - y.ravel()) ** 2).sum(); print(f'== {k}, own 24-mile cell, {q}: {T.sum()} days, {y.sum()} event cells'); W = day[T] // 7; uw = np.unique(W); wi = np.searchsorted(uw, W); rng = np.random.default_rng(0); DR = [np.bincount(rng.integers(0, len(uw), len(uw)), minlength=len(uw))[wi] for _ in range(1000)]; R = {}
        for nm, (P, C) in F.items():
            if P is None: c = C[T]; p = None
            else:
                pv, pt_ = (KEEP[nm, q][V], KEEP[nm, q][T]) if nm.startswith('OURS') else (P[V], P[T]); f = fit(logit(np.maximum(pv, 1e-5)).ravel()[::3, None], Q[V].ravel()[::3]); p = f(logit(np.maximum(pt_, 1e-5)).ravel()[:, None]).reshape(y.shape); pv = f(logit(np.maximum(pv, 1e-5)).ravel()[:, None]); c = p >= cutoff(pv, Q[V].ravel())
            h, u = (c & y).sum(1), (c | y).sum(1); e = np.full(len(y), np.inf) if p is None else ((p - y) ** 2).sum(1); R[nm] = (e, h, u, 1 - e.sum() / e0, h.sum() / max(u.sum(), 1)); print(f'  {nm:50s} accuracy {R[nm][3]:+.4f} ranking {0 if p is None else roc_auc_score(y.ravel(), p.ravel()):.4f} warnings {R[nm][4]:.4f}')
        sp = [a for a in F if '13 UTC' in a]; ba, bw = max(sp, key=lambda a: R[a][3]), max(sp, key=lambda a: R[a][4])
        for a in F:
            if a.startswith('OURS'): x1 = np.mean([((R[ba][0] - R[a][0]) * d).sum() > 0 for d in DR]); x2 = np.mean([(R[a][1] * d).sum() / (R[a][2] * d).sum() > (R[bw][1] * d).sum() / (R[bw][2] * d).sum() for d in DR]); print(f"    {a} minus SPC's best: accuracy {R[a][3] - R[ba][3]:+.4f} ({100 * x1:.1f}%), warnings {R[a][4] - R[bw][4]:+.4f} ({100 * x2:.1f}%)", flush=True)
def run(k):
    F.clear(); w = 'hail' if 'hail' in k else 'wind'; sig = k.startswith('sig'); Y = S['y_' + k]; C0 = CLS[k][np.minimum(doy, 366) - 1]; lc = np.log(C0); T_ = [q for q in TESTS if not (k == 'sigwind' and q == 2026)]; e0, h0 = np.nan_to_num(S[w + '_d1_1200'][:, 0]), np.minimum(np.nan_to_num(S[w + '_d1_1200'][:, 1]), 1); s0, g0 = S[w + '_d1_1300'][:, 0], np.minimum(np.nan_to_num(S[w + '_d1_1300'][:, 1]), 1); SE, HE, SS, HS = smooth(e0, 1.), smooth(h0, 1.), smooth(s0, 1.), smooth(g0, 1.); ok = (yr >= 2019) & (yr < FY) & ~np.isnan(s0[:, 0]) & rep
    early = lambda i: c_([logit(np.maximum(SE[i].ravel(), .001)), SE[i].ravel(), HE[i].ravel(), lc[i].ravel(), np.repeat(QUIET[i], n)]); late = lambda i: c_([logit(np.maximum(SS[i].ravel(), .001)), SS[i].ravel(), HS[i].ravel(), lc[i].ravel()]); lat2 = lambda i: c_([logit(np.maximum(s0[i].ravel(), .002)), s0[i].ravel() > 0, g0[i].ravel(), lc[i].ravel()]); pla = lambda i: c_([lc[i].ravel(), np.repeat(QUIET[i], n), np.repeat(QUIET[i], n) * lc[i].ravel()])
    def base(fe):
        P = np.full(Y.shape, np.nan, np.float32)
        def ft(V): i = np.nonzero(V)[0]; t = (np.arange(len(i))[:, None] + np.arange(n)[None]).ravel() % 3 == 0; return fit(np.concatenate([fe(i[a:a + 200])[t[a * n:(a + 200) * n]].astype(np.float32) for a in range(0, len(i), 200)]), Y[V].ravel()[t])
        def pr(f, T): i = np.nonzero(T)[0]; P[T] = np.concatenate([f(fe(i[a:a + 200])) for a in range(0, len(i), 200)]).reshape(-1, n)
        for q in range(2020, max(T_) + 1): pr(ft(ok & (yr < q)), ok & (yr == q))
        pr(ft(ok & (yr == 2020)), ok & (yr == 2019)); return P
    cutf = lambda P: {q: cutoff(P[ok & (yr < q)].ravel(), Y[ok & (yr < q)].ravel()) for q in T_}
    def put(nm, P, cut): C = np.zeros(P.shape, bool); [C.__setitem__(yr == q, P[yr == q] >= cut[q]) for q in T_]; F[nm] = (P, C)
    E0, A0 = base(early), base(pla); put('SPC 06 UTC outlook, re-tuned (start of version B)', E0, cutf(E0)); st = np.where(np.isnan(s0), 0, s0)
    if sig: F['NOAA SPC 13 UTC, hatched area as issued'] = (None, g0 >= 1)
    else: put('NOAA SPC 13 UTC, as issued', st, cutf(st))
    a = base(lat2); put('NOAA SPC 13 UTC, re-tuned', a, cutf(a)); a = base(late); put('NOAA SPC 13 UTC, smoothed, re-tuned', a, cutf(a)); yl = Y[ids][live].astype(np.float32); D.set_label(yl[thin]); okr = ok[ids]; w4 = wk[ids]
    for ver, st0, nc in (('A', A0, NC - parts[-1]), ('B', E0, NC)):
        D.set_init_score(logit(st0[ids])[live][thin]); con = [1.] * nc + [0.] * (NC - nc); O = {}
        for q in T_:
            L = np.stack([logit(st0).astype(np.float32)] * len(ROUNDS)); V = (yr[ids] < q) & okr
            def go(tr, te, ps):
                l = live[te]; Xt = X[te[rd]]; A = np.zeros((len(ROUNDS), len(Xt)), np.float32); s = D.subset(np.nonzero(tr[rd[thin]])[0])
                for p in ps:
                    m = lgb.train({**PAR, **p, 'feature_contri': con}, s, max(ROUNDS)); HOLD[k, ver, q, len(ps), p['seed']] = m
                    for j, r in enumerate(ROUNDS): A[j] += m.predict(Xt, raw_score=True, num_iteration=r) / len(ps)
                for j in range(len(ROUNDS)): b = L[j][ids[te]]; b[l] += A[j]; L[j][ids[te]] = b
            P1, P2 = dict(seed=1), dict(seed=2, num_leaves=5, feature_fraction=.2); go(V, yr[ids] == q, [P1, P2]); go(V & (w4 % 2 != 0), V & (w4 % 2 == 0), [P1]); go(V & (w4 % 2 == 0), V & (w4 % 2 != 0), [P1]); O[q] = L; KEEP[f'OURS {ver}, {ROUNDS[-1]} rounds', q] = ex(L[-1])
        for j, r in enumerate(ROUNDS):
            P = np.full(Y.shape, np.nan, np.float32); cut = {}
            for q in T_: p = ex(O[q][j]); P[yr == q] = p[yr == q]; V = ok & (yr < q); cut[q] = cutoff(p[V].ravel(), Y[V].ravel())
            put(f'OURS {ver}, {r} rounds', P, cut)
        print(k, ver, round(time.time() - t0), 's', flush=True)
    for per in ([tuple(T_)] if len(T_) > 1 else []) + [(q,) for q in T_]:
        m = ok & np.isin(yr, per); y = Y[m]; c = C0[m]; e_ = ((c - y) ** 2).sum(1); W = day[m] // 7; uw = np.unique(W); wi = np.searchsorted(uw, W); rng = np.random.default_rng(0); DR = [np.bincount(rng.integers(0, len(uw), len(uw)), minlength=len(uw))[wi] for _ in range(1000)]; S_ = {}; print(f'== {k}, {per}: {m.sum()} days, {y.sum()} event points')
        for nm, (P, C) in F.items():
            C = C[m]; h, u = (C & y).sum(1), (C | y).sum(1); e = np.full(len(y), np.inf) if P is None else ((P[m] - y) ** 2).sum(1); S_[nm] = (e, h, u, 1 - e.sum() / e_.sum(), h.sum() / max(u.sum(), 1)); print(f'  {nm:50s} accuracy {S_[nm][3]:+.4f} ranking {0 if P is None else roc_auc_score(y.ravel(), P[m].ravel()):.4f} warnings {S_[nm][4]:.4f} caught {h.sum() / y.sum():.3f} false alarms {1 - h.sum() / max(C.sum(), 1):.3f}')
        sp = [a for a in F if '13 UTC' in a]; ba, bw = max(sp, key=lambda a: S_[a][3]), max(sp, key=lambda a: S_[a][4])
        for a in F:
            if a.startswith('OURS'): x1 = np.mean([((S_[ba][0] - S_[a][0]) * q).sum() > 0 for q in DR]); x2 = np.mean([(S_[a][1] * q).sum() / (S_[a][2] * q).sum() > (S_[bw][1] * q).sum() / (S_[bw][2] * q).sum() for q in DR]); print(f"    {a} minus SPC's best: accuracy {S_[a][3] - S_[ba][3]:+.4f} ({100 * x1:.1f}%), warnings {S_[a][4] - S_[bw][4]:+.4f} ({100 * x2:.1f}%)", flush=True)
    np.savez_compressed(f'final_{k}.npz', day=day[yr >= 2025], **{a.replace(' ', '_').replace(',', ''): F[a][0][yr >= 2025].astype(np.float32) for a in F if F[a][0] is not None}) if MODE == 'final' else None
    if MODE == 'final': own_cell(k, Y, C0, ok, T_)
if __name__ == '__main__':
    for k in TG: run(k)
