# Harrington Weather - the one-day snow and heavy-rain forecasts with the ingredients a forecaster looks at (rising air, moisture supply, wind blowing uphill, melting
# layers, the snow-growth zone, the flow aloft) and, for heavy rain, his multi-gradient analysis (boundaries, wind currents, change and combinations at every height), on top of the two starting points of world_live.py. NOAA HRRR 18 UTC run, hours 8 and 11, as issued.
# Same steps as race/world/world_ingfreeze.py, with its frozen trees and last step. Michael Hugh Harrington. Patent Pending. Measured model outputs only.
# Usage (work folder must hold stations.csv and hrrr_points.npz):  python ingr_live.py fetch <work> <evening date> <ingr|multi|ingr_d2|multi_d2>
#        python ingr_live.py <work> <models> <snow|rain> <evening date> <ens folder> <out.csv>
import datetime as dtm, os, shutil, sys, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, '..', 'race', 'ingredients'), os.path.join(HERE, '..', 'race', 'multi')]
def fetch(work, D, kind):
    """kind ingr: race/ingredients/ingr.py;  kind multi: race/multi/multi.py (one kind per process, the second changes the field list of the first)"""
    os.chdir(work); two = kind.endswith('_d2'); folder, kind = kind, kind.split('_')[0]; f = f'{folder}/{D:%Y%m%d}.npy'          # _d2: two days ahead, from the run of the day before
    run, hours = (D - dtm.timedelta(days=1), (32, 35)) if two else (D, (8, 11))
    if os.path.exists(f): return
    shutil.copy('hrrr_points.npz', 'points.npz'); a = sys.argv; sys.argv = [kind, '0', '1']; import ingr
    if kind == 'multi': import multi
    sys.argv = a; from concurrent.futures import ThreadPoolExecutor
    ex = ThreadPoolExecutor(14); A = [ingr.hour(run, h, ex) for h in hours]
    if any(x is None for x in A): sys.exit('HRRR 18 UTC run not complete')
    gone = [n for x in A for n, v in x.items() if np.isnan(v).all()]
    if gone: sys.exit(f'HRRR fields missing: {gone}')
    if kind == 'ingr': X = np.concatenate([ingr.table(x) for x in A], 1)
    else: a, b = (multi.table(x)[1] for x in A); X = np.concatenate([(a + b) / 2, b - a], 1)
    os.makedirs(folder, exist_ok=True); np.save(f, X); print(kind, D, X.shape)
def finish(M, P, clim, s1, s2, E1, E2, F, ST, month):
    """the race's own columns, then the frozen trees and last step"""
    from ladder_live import logit; from plain_trees import chance
    c_ = np.column_stack; TG = M['cat']; n = len(ST); lc = np.log(clim.astype(np.float32) + 1e-4)
    cx = c_([logit(p) for p in P] + [logit(P[q]) - logit(P[q + 1]) for q in range(3)] + [lc]); LAD = c_([s1, s2]); reg = np.digitize(ST.lat.values, [33, 40]) * 4 + np.digitize(ST.lon.values, [-110, -97, -85]); mon = np.full(n, month)
    trend = E1[:, 8:11] - E2[:, 8:11]; N = 13; ev = 2 if TG == 'snow' else 5; w = 11 if TG == 'snow' else ev; L = lambda v: logit(np.clip(v, 0.004, 0.996))
    XA = c_([cx, LAD, E1, E2, trend, ST.elev.values, reg, mon]).astype(np.float32); XE = c_([E1, E2, trend, lc, ST.elev.values, reg, mon]).astype(np.float32); t = lambda k, X: logit(chance(M['trees'][k], X))
    EXS = c_([L(E1[:, w]), L(E1[:, ev]), L(E1[:, ev - 1]), E1[:, 8:11], lc] + [c_([L(E1[:, N * q + w]), E1[:, N * q + 8:N * q + 11]]) for q in (1, 2, 3)])
    X = c_([cx, LAD, EXS, t('hE', XE), t('hA', XA), t('extra', c_([XA, F]))]); mu, sd, co, b = M['last']; return 1 / (1 + np.exp(-(((np.nan_to_num(X) - mu) / sd) @ co + b)))
if __name__ == '__main__':
    if sys.argv[1] == 'fetch': fetch(sys.argv[2], dtm.date.fromisoformat(sys.argv[3]), sys.argv[4]); sys.exit()
    from ladder_live import model, sizes, signal; from world_live import at_places
    work, models, cat, D, ens, out = sys.argv[1], os.path.abspath(sys.argv[2]), sys.argv[3], dtm.date.fromisoformat(sys.argv[4]), os.path.abspath(sys.argv[5]), os.path.abspath(sys.argv[6])
    os.chdir(work); M = model(models, f'ingr_{cat}1'); assert M['cat'] == cat; I = []
    for kind, cols in M['uses']:
        f = f'{kind}/{D:%Y%m%d}.npy'
        if not os.path.exists(f): sys.exit(f'no {kind} measurements; the forecast without them stays')
        I.append(np.load(f, allow_pickle=False)[:, cols])
    ST = pd.read_csv('stations.csv'); q = f'parts_{cat}_{D:%Y%m%d}.npz'
    if os.path.exists(q): z = np.load(q, allow_pickle=False); P, clim, s1, s2, ok = (z[k] for k in ('P', 'clim', 's1', 's2', 'ok'))
    else: P, clim, ok = sizes(models, cat, 1, D); s1, s2 = (signal(sizes(models, cat, k, D)[0]) for k in (2, 3))
    F = np.column_stack(I); assert F.shape == (len(ST), M['nf']); E1, E2 = (at_places(f'{ens}/{D:%Y%m%d}_{k}.npz', ST) for k in (1, 2))
    p = finish(M, P, clim, s1, s2, E1, E2, F, ST, D.month); os.makedirs(os.path.dirname(out), exist_ok=True)
    pd.DataFrame({'sid': ST.sid, 'lat': ST.lat, 'lon': ST.lon, 'p': np.round(p, 4)})[ok].to_csv(out, index=False); print(cat, D, 'with the ingredients, places', int(ok.sum()), 'max chance', round(float(p[ok].max()), 3))
