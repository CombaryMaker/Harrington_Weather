# the app's hail and wind code (pipeline/severe_live.py) against the research code, on days drawn at random from 2025 and 2026. Run in the research folder; argument 1: the repository.
import sys; R = sys.argv[1]; sys.path.insert(0, R + '/pipeline'); import numpy as np, joblib, datetime as dtm, lightgbm as lgb, severe_live as V, torn_live as T
M = joblib.load(R + '/models/severe.joblib'); S = np.load('base.npz'); days = S['days']; O1 = {w: S[w + '_d1_1200'] for w in ('hail', 'wind')}; O2 = {w: S[w + '_d2_1730'] for w in ('hail', 'wind')}; z = np.load('sf.npz'); ids, live = z['ids'], z['live']; X = np.memmap('sf_X.bin', np.float32, 'r', shape=tuple(z['shape'])); st = np.r_[0, np.cumsum(live.sum(1))]
tr = {k: [lgb.Booster(model_file=f'app_{k}_tree{q}.txt') for q in (0, 1)] for k in M['models']}; pick = sorted(np.random.default_rng(7).choice(np.nonzero(days[ids] >= dtm.date(2025, 1, 1).toordinal())[0], 12, replace=False)); f_ = lambda v: 1 / (1 + np.exp(-v))
for c, q in enumerate(pick):
    a = ids[q]; d = dtm.date.fromordinal(int(days[a])); y = d - dtm.timedelta(1); A = 'https://www.spc.noaa.gov/products/outlook/archive/'
    if c % 4 == 0: b1, b2 = T.get(f'{A}{d.year}/day1otlk_{d:%Y%m%d}_1200-shp.zip'), T.get(f'{A}{y.year}/day2otlk_{y:%Y%m%d}_1730-shp.zip'); O = {w: (T.outlook(b1, M['lat'], M['lon'], w), T.outlook(b2, M['lat'], M['lon'], w)) for w in O1}; mod = V.storm_model; src = 'fresh from NOAA'
    else:
        O = {w: (np.nan_to_num(O1[w][a]), None if np.isnan(O2[w][a, 0, 0]) else O2[w][a]) for w in O1}; s, h = np.load(f's40/{d:%Y%m%d}.npz'), np.load(f'h40/{d:%Y%m%d}.npz'); mod = lambda _: (s['u'], s['e'], h['u'], h['e']); src = 'stored'
    Z, x, l = V.forecast(M, d, O, mod, None, True); r = np.asarray(X[st[q]:st[q + 1]]); same = (l == live[q]).all()
    if not same: print(d, src, 'different points', l.sum(), live[q].sum()); continue
    df = np.abs(np.nan_to_num(x) - np.nan_to_num(r)) / np.maximum(np.abs(np.nan_to_num(r)), .05); C = np.stack([np.where(np.isnan(r[:, k]), 0, 1 + np.searchsorted(E, r[:, k], side='right')) for k, E in enumerate(M['edges'])], 1); D = V.Day(M, d, O); W = {}
    for k in tr: W[k] = D.begin(k, M['models'][k]['start']); W[k][l] += np.mean([t.predict(C, raw_score=True) for t in tr[k]], 0)
    W['sighail'] = np.minimum(W['sighail'], W['hail']); print(d, src, '| same points', same, '| inputs off by more than 0.1%:', int((df > 1e-3).sum()), 'of', df.size, sorted(set(np.nonzero((df > 1e-3).any(0))[0]))[:12], '| largest difference in the chance', {k: f'{np.abs(f_(Z[k]) - f_(W[k])).max():.1e}' for k in W}, '| highest chance', {k: round(float(f_(Z[k]).max()), 3) for k in W}, flush=True)
