# TORNADO, fourth attempt: the frozen test. Usage: python3 final.py any|sig      Michael Hugh Harrington. Patent Pending. Measured values only. Rules: RULES-TORNADO-2026-12-24.txt
from ideas import *; import lib; from lib import *; import os, sys, json; t0 = time.time(); lib.PAR.update(learning_rate=.04, max_bin=63); SIG = sys.argv[1] == 'sig'; BN = 3 if SIG else 1
YA = B['sig'] if SIG else Y; import lib as L_; L_.Y = YA; TESTS = (2025,) if SIG else (2025, 2026); ALLT = (2023, 2024) + TESTS
if SIG: CLIM[:] = np.maximum(CLIM * .13, 2e-6)                       # share of EF2+ among tornado points in the climatology years is about one in eight; re-tuned rows do not depend on it
NA = B['nado'][:, BN] / 100; S13 = B['d1_1300'][:, 0]; S13s = np.minimum(np.nan_to_num(B['d1_1300'][:, 1]), 1); ok = ~np.isnan(NA[:, 0]) & ~np.isnan(S13[:, 0]) & (yr <= max(TESTS)); ids = np.nonzero(ok)[0]
live = np.array([gaussian_filter(grid(B['nado'][a, 1] / 100), 1)[jj, ii] for a in ids]) > 5e-4; NF = 59; X = np.full((int(live.sum()), 44 + 59 + 59 + 10), np.nan, np.float32); p0 = 0; nh = 0
for a, l in zip(ids, live):
    k = int(l.sum()); q = X[p0:p0 + k]; q[:, :44] = nado_feats([a])[0][l]; q[:, 162:] = spc_feats([a])[0][l]
    if os.path.exists(f'h40/{dtm.date.fromordinal(int(day[a])):%Y%m%d}.npz'): q[:, 44:103] = hrrr_feats(a)[l]; q[:, 103:162] = ideas(a)[l]; nh += 1
    p0 += k
print('days', len(ids), 'with storm models', nh, 'rows', X.shape, round(time.time() - t0), 's', flush=True)
class R2(Race):
    def __init__(s, X): s.ids, s.live, s.X = ids, live, X; s.rd = np.repeat(np.arange(len(ids)), n).reshape(len(ids), n)[live]; s.Y = YA[ids]; s.y = s.Y[live].astype(np.float32); s.base = logit(NA[ids]).astype(np.float32); s.b = s.base[live]; s.yi = yr[ids]; s.wk = day[ids] // 7; s.D = lgb.Dataset(X, label=s.y, init_score=s.b, params=lib.PAR, free_raw_data=False).construct()
SETS = {'all': list(range(162)), 'globe': list(range(103)) + list(range(135, 142)), 'spc': list(range(172))}; LG = {}
for nm, c in SETS.items():
    s = R2(X[:, c] if len(c) < 172 else X)
    for sd, par in ((1, dict(seed=1)), (2, dict(seed=2, num_leaves=5, feature_fraction=.2))):
        for q in ALLT:
            V, T = s.yi < q, s.yi == q; P = np.full(s.Y.shape, np.nan, np.float32); P[T] = s.out(s.fit(V, 100, par), T); f = s.fold(V, 100, par); P[V] = f[V]; LG[nm, sd, q] = logit(P)
    print(nm, round(time.time() - t0), 's', flush=True); YY, yi = s.Y, s.yi; del s
ex = lambda v: 1 / (1 + np.exp(-v)); F = {}
def put(nm, fn):
    P, C = np.full(YY.shape, np.nan), np.zeros(YY.shape, bool)
    for q in ALLT: Z = fn(q); V, T = yi < q, yi == q; P[T] = Z[T]; C[T] = Z[T] >= cutoff(Z[V].ravel(), YY[V].ravel())
    F[nm] = (P, C)
put('OURS, version A (no SPC product)', lambda q: ex(np.mean([LG[a, b, q] for a in ('all', 'globe') for b in (1, 2)], 0)))
put("OURS, version B (+ SPC's earlier outlooks)", lambda q: ex(np.mean([LG[a, b, q] for a in SETS for b in (1, 2)], 0)))
put('Nadocast alone, 00 UTC', lambda q: NA[ids])
SS = smooth(S13, 1.0); H = smooth(S13s, 1.0); lc = np.log(CLIM); allv = ~np.isnan(S13[:, 0])
def spc(nm, X_, raw=None):
    P, C = np.full(YY.shape, np.nan), np.zeros(YY.shape, bool)
    for q in ALLT:
        V = allv & (yr < q); T = ids[yi == q]; yv = YA[V].ravel()
        if raw is not None: P[yi == q] = raw[T]; C[yi == q] = raw[T] >= cutoff(raw[V].ravel(), yv); continue
        f = fit(X_(V), yv); P[yi == q] = f(X_(T)).reshape(len(T), n); C[yi == q] = P[yi == q] >= cutoff(f(X_(V)), yv)
    F[nm] = (P, C)
c_ = np.column_stack
spc('NOAA SPC 13 UTC, as issued', None, S13s * .10 if SIG else S13)
spc('NOAA SPC 13 UTC, re-tuned', lambda i: c_([logit(np.maximum(S13[i].ravel(), .002)), S13[i].ravel() > 0, S13s[i].ravel(), lc[i].ravel()]))
spc('NOAA SPC 13 UTC, smoothed, re-tuned', lambda i: c_([logit(np.maximum(SS[i].ravel(), .001)), SS[i].ravel(), H[i].ravel(), lc[i].ravel()]))
np.savez_compressed(f'final_{sys.argv[1]}.npz', ids=ids, **{f'P{k}': v[0].astype(np.float32) for k, v in enumerate(F.values())}, **{f'C{k}': v[1] for k, v in enumerate(F.values())}, names=np.array(list(F)))
K = list(F); SP = K[3:]
for per in ((2023, 2024),) + tuple((q,) for q in TESTS):
    m = np.isin(yi, per); y = YY[m]; c = CLIM[ids][m]; e0 = ((c - y) ** 2).sum(1); w = day[ids][m] // 7; uw = np.unique(w); wi = np.searchsorted(uw, w); rng = np.random.default_rng(0); D = [np.bincount(rng.integers(0, len(uw), len(uw)), minlength=len(uw))[wi] for _ in range(1000)]
    miss = np.isin(yr, per) & ~ok; print(f'\n== {sys.argv[1]} tornado, {per}: {m.sum()} days, {int(y.sum()):,} event points of {y.size:,}; days not scored (no Nadocast run) {miss.sum()}, with {int(YA[miss].sum())} event points'); S_ = {}
    for k in K:
        P, C = F[k][0][m], F[k][1][m]; e = ((P - y) ** 2).sum(1); h, u_ = (C & y).sum(1), (C | y).sum(1); S_[k] = (e, h, u_, 1 - e.sum() / e0.sum(), h.sum() / max(u_.sum(), 1)); print(f'  {k:44s} accuracy {S_[k][3]:+.4f}  ranking {roc_auc_score(y.ravel(), P.ravel()):.4f}  warnings {S_[k][4]:.4f}  caught {h.sum() / y.sum():.3f}  false alarms {1 - h.sum() / max(C.sum(), 1):.3f}')
    ba, bw = max(SP, key=lambda k: S_[k][3]), max(SP, key=lambda k: S_[k][4])
    for k in K[:3]:
        for opp_a, opp_w, nm in ((ba, bw, "SPC's best"),) + (((K[2], K[2], 'Nadocast alone'),) if k != K[2] else ()):
            a = np.mean([((S_[opp_a][0] - S_[k][0]) * q).sum() > 0 for q in D]); b = np.mean([(S_[k][1] * q).sum() / max((S_[k][2] * q).sum(), 1) > (S_[opp_w][1] * q).sum() / max((S_[opp_w][2] * q).sum(), 1) for q in D]); print(f'    {k} vs {nm}: accuracy {S_[k][3] - S_[opp_a][3]:+.4f} (ahead in {100 * a:.1f}% of redraws), warnings {S_[k][4] - S_[opp_w][4]:+.4f} (ahead in {100 * b:.1f}%)')
print('done', round(time.time() - t0), 's')
