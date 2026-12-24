# Harrington Weather - the one- to five-day snow and heavy-rain forecasts with two starting points: NOAA's models and ECMWF's 50-member ensemble (ECMWF open
# data, CC-BY-4.0, 12 UTC run, out about 20:05 UTC). Design: Michael Hugh Harrington (Sets, cascades, multi-line, multi-size Complexity). Patent Pending.
# Same steps as race/world/world_score.py, with its frozen trees and last step. Measured model outputs only.
# Usage: python world_live.py fetch <1..5> <evening date> <ens folder>
#        python world_live.py <work folder with the NOAA inputs> <models folder> <key such as snow2> <evening date> <ens folder> <out.csv>
import datetime as dtm, os, sys, numpy as np, pandas as pd
from concurrent.futures import ThreadPoolExecutor
from scipy.ndimage import uniform_filter
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, '..', 'race', 'world')]
def fetch(lead, D, folder):
    import ens_open as e
    os.makedirs(folder, exist_ok=True); pool = ThreadPoolExecutor(24)
    for l in ([lead, lead + 1] if lead < 5 else [lead]):
        f = f'{folder}/{D:%Y%m%d}_{l}.npz'
        if os.path.exists(f): continue
        R = D - dtm.timedelta(days=l - 1); h = 24 * (l - 1); cold = D.month in (10, 11, 12, 1, 2, 3, 4)
        x0, x1 = e.field(R, h + 12, 'tp', pool), e.field(R, h + 18, 'tp', pool); T = e.field(R, h + 18, '2t', pool) if cold else None
        if x0 is None or x1 is None or (cold and T is None): sys.exit(f'ECMWF run {R} 12 UTC, {l} days ahead: not complete')
        if len(x1['na']) != 50: print('ECMWF members', len(x1['na']))
        e.save(f, x1['na'] - x0['na'], T['na'] if cold else None); print('ECMWF run', R, 'for the evening of', D, 'members', len(x1['na']))
def at_places(f, ST):
    """as race/world/ens_feats.py: 13 columns x 4 sizes at the nearest grid point"""
    z = np.load(f); n = z['na_n'] / float(z['members']); a = [*n, *np.log1p(z['na_m'] / 100.0)]; a += [z['na_s'] / 50.0, z['na_t'] / 100.0] if 'na_s' in z.files else [np.zeros(n.shape[1:]), np.full(n.shape[1:], np.nan)]
    j = np.clip(np.round((ST.lat.values - 24) / .25).astype(int), 0, 104); i = np.clip(np.round((ST.lon.values + 126) / .25).astype(int), 0, 240)
    return np.concatenate([np.stack([(uniform_filter(np.asarray(v, np.float32), q) if q > 1 else np.asarray(v, np.float32))[j, i] for v in a], 1) for q in (1, 3, 5, 9)], 1).astype(np.float32)
def assemble(M, P, clim, s1, s2, E1, E2, ST, month):
    """the race's own columns (world_score.py), then the frozen trees and last step"""
    from ladder_live import logit
    c_ = np.column_stack; TG, K = M['cat'], M['lead']; n = len(ST); lc = np.log(clim.astype(np.float32) + 1e-4); own = np.mean([logit(p) for p in P], 0)
    cx = c_([logit(p) for p in P] + [logit(P[q]) - logit(P[q + 1]) for q in range(3)] + [lc]); LAD = c_([s1, own if s2 is None else s2]); reg = np.digitize(ST.lat.values, [33, 40]) * 4 + np.digitize(ST.lon.values, [-110, -97, -85]); mon = np.full(n, month)
    G = [E1] + ([E2] if E2 is not None else []); trend = E1[:, 8:11] - E2[:, 8:11] if E2 is not None else np.zeros((n, 3), np.float32); N = 13; ev = 2 if TG == 'snow' else 5; L = lambda v: logit(np.clip(v, 0.004, 0.996)); w = 11 if TG == 'snow' else ev
    hA = logit(M['trees']['hA'].predict_proba(c_([cx, LAD, *G, trend, ST.elev.values, reg, mon]).astype(np.float32))[:, 1]); hE = logit(M['trees']['hE'].predict_proba(c_([*G, trend, lc, ST.elev.values, reg, mon]).astype(np.float32))[:, 1])
    EXS = c_([L(E1[:, w]), L(E1[:, ev]), L(E1[:, ev - 1]), E1[:, 8:11], lc] + [c_([L(E1[:, N * q + w]), E1[:, N * q + 8:N * q + 11]]) for q in (1, 2, 3)])
    X = {'Ours, both, simple': c_([cx, LAD, EXS]), 'Ours, both, model': c_([cx, hA]), 'Ours, both, all': c_([cx, LAD, EXS, hE, hA])}[M['variant']]; mu, sd, lr = M['last']
    return lr.predict_proba((np.nan_to_num(X) - mu) / sd)[:, 1]
def forecast(models, key, D, ens):
    from ladder_live import model, sizes, signal
    cat, K = key[:-1], int(key[-1]); M = model(models, f'world_{key}'); assert (M['cat'], M['lead']) == (cat, K); ST = pd.read_csv('stations.csv'); P, clim, ok = sizes(models, cat, K, D)
    s1 = signal(sizes(models, cat, K + 1, D)[0]); s2 = signal(sizes(models, cat, K + 2, D)[0]) if K < 5 else None
    E1 = at_places(f'{ens}/{D:%Y%m%d}_{K}.npz', ST); E2 = at_places(f'{ens}/{D:%Y%m%d}_{K + 1}.npz', ST) if K < 5 else None
    if K == 1: np.savez(f'parts_{cat}_{D:%Y%m%d}.npz', P=np.array(P), clim=clim, s1=s1, s2=s2, ok=ok)      # used again by ingr_live.py, to save time
    return assemble(M, P, clim, s1, s2, E1, E2, ST, D.month), ok, ST
if __name__ == '__main__':
    if sys.argv[1] == 'fetch': fetch(int(sys.argv[2]), dtm.date.fromisoformat(sys.argv[3]), sys.argv[4]); sys.exit()
    work, models, key, D, ens, out = sys.argv[1], os.path.abspath(sys.argv[2]), sys.argv[3], dtm.date.fromisoformat(sys.argv[4]), os.path.abspath(sys.argv[5]), os.path.abspath(sys.argv[6])
    os.chdir(work); p, ok, ST = forecast(models, key, D, ens); os.makedirs(os.path.dirname(out), exist_ok=True)
    pd.DataFrame({'sid': ST.sid, 'lat': ST.lat, 'lon': ST.lon, 'p': np.round(p, 4)})[ok].to_csv(out, index=False); print(key, D, 'with ECMWF, places', int(ok.sum()), 'max chance', round(float(p[ok].max()), 3))
