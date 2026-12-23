# Harrington Weather - the one- to five-day snow and heavy-rain forecasts with the ladder: our own earlier forecasts for the same evening
# (issued one and two days before) are part of the forecast. Design: Michael Hugh Harrington. Patent Pending. Measured model outputs only.
# Works in any folder of places: the 384 stations, or the small map cells (race/cells, with near.npz).
# Usage: python ladder_live.py <work folder> <models folder> <key such as snow2> <evening date> <out.csv> [station work folder, for the small cells]
import datetime as dtm, hashlib, os, sys, numpy as np, pandas as pd, joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'race', 'days'))
from patch_days import live_fragments, SETS, ROOT, REPLAY
from patch import live_fragments as tonight_fragments
from clim_at import clim_at
from wxcalc import heat_index, wind_chill
def clip(p): return np.clip(np.asarray(p, np.float32), 1e-6, 1 - 1e-6)
def logit(p): return np.log(clip(p) / (1 - clip(p))).astype(np.float32)
_CACHE = {}
def model(folder, key):
    """integrity: a model file must match the SHA-256 recorded beside it, or it is not loaded"""
    f = os.path.join(folder, key + '.joblib')
    if f not in _CACHE:
        if hashlib.sha256(open(f, 'rb').read()).hexdigest() != open(f + '.sha256').read().split()[0].lower(): sys.exit(f'{key}: model file does not match its recorded SHA-256; not loading it')
        _CACHE[f] = joblib.load(f)
    return _CACHE[f]
def sizes(models, cat, lead, D, complete=True):
    """the four size forecasts of the frozen race model at the places of the current folder, for the evening of date D"""
    M = model(models, f'{cat}{lead}' if lead > 1 else cat); ST = pd.read_csv('stations.csv'); NS = len(ST)
    f = f'hrrr_{cat}/{D:%Y%m%d}.npy' if lead == 1 else f"day{lead}/{'hrrr' if lead == 2 else 'gfs'}_{cat}/{D:%Y%m%d}.npy" if lead < 4 else f'd{lead}/{cat}/{D - dtm.timedelta(days=lead - 1):%Y%m%d}.npy'
    if not os.path.exists(f): sys.exit(f'no inputs: {f}')
    H = np.load(f, allow_pickle=False)[None].astype(np.float32)
    if complete and np.isnan(H[0]).all(0).any(): sys.exit(f'incomplete inputs: {f}')
    di, si = np.zeros(NS, int), np.arange(NS); mon = np.full(NS, D.month); off = np.zeros(NS, bool)
    g = dict(SMOKE=False, np=np, pd=pd, dtm=dtm, os=os, LogisticRegression=LogisticRegression, HistGradientBoostingClassifier=HistGradientBoostingClassifier, roc_auc_score=lambda *a: 0.0, ST=ST, NS=NS, H=H, days=[D], D=1, N=NS, _M=M,
             di=di, si=si, mon=mon, yr=np.full(NS, D.year), yf=np.full(NS, D.year), tr=off, te=off, y=off, log=lambda *a: None, logit=logit, heat_index=heat_index, wind_chill=wind_chill)
    clim = clim_at(M['CLIM'], mon, si).astype(np.float32); g['clim'] = clim; g['lc'] = np.log(clim + 1e-4).astype(np.float32)
    if lead < 4: pre, frag = live_fragments(f'{cat}{lead}') if lead > 1 else tonight_fragments(cat); exec(pre, g); exec(compile(frag, f'{cat}{lead} (live)', 'exec'), g)
    else:
        t = open(os.path.join(ROOT, 'race', 'days', 'race_long.py')).read(); L = t.split('\n'); at = lambda s, a=0: next(i for i in range(a, len(L)) if L[i].startswith(s))
        rep = '\n'.join(l for l in REPLAY.strip('\n').split('\n') if l != 'P = {}')
        code = [L[at('def lp(x)')], L[at('def KF(k)')], L[at('FN = {')], L[at('lat, lon = ')], L[at('sea = {')]] + L[at('def V(kind'):at('log(TG,')] + L[at('c_ = np.column_stack'):at('def hgb(')] + rep.split('\n') + ['OBS = None', 'P = {}; va = yr == 0'] + L[at("for q, name in ((0, 'grid point')"):at('# ---------- NOAA: the same GFS run')]
        g.update(TG=cat, LEAD=lead, HX={cat: H}); exec(compile('\n'.join(code), f'{cat}{lead} (live)', 'exec'), g)
    assert g['_IO'][0] == len(M['oof']) and g['_IS'][0] == len(M['sets']), 'frozen model and race script are out of step'
    if lead == 1: clim = clim_at(model(models, f'{cat}2')['CLIM'], mon, si).astype(np.float32)      # the last step was fitted with the two-day climatology
    return [g['P'][q] for q in range(4)], clim, ~np.isnan(H[0]).all(1)
def signal(P): return np.mean([logit(p) for p in P], 0)
def cross(P, clim): return np.column_stack([logit(p) for p in P] + [logit(P[q]) - logit(P[q + 1]) for q in range(3)] + [np.log(clim + 1e-4)])
def near_mean(s, own):
    """mean of the station signal within 130 miles of each place (a station itself is left out)"""
    A, B = pd.read_csv('stations.csv'), pd.read_csv(os.path.join(ROOT, 'race', 'days', 'stations.csv')); la, lo, lb, lp = (np.radians(x.values) for x in (A.lat, A.lon, B.lat, B.lon))
    d = 3959 * 2 * np.arcsin(np.sqrt(np.clip(np.sin((la[:, None] - lb) / 2) ** 2 + np.cos(la[:, None]) * np.cos(lb) * np.sin((lo[:, None] - lp) / 2) ** 2, 0, 1)))
    w = (d <= 130) & ((d > 0) if own else True); return np.where(w.any(1), (w @ s) / np.maximum(w.sum(1), 1), np.nan)
def inputs(models, cat, lead, D, stations):
    P, clim, ok = sizes(models, cat, lead, D); s = signal(P); X = [cross(P, clim)]; here = os.getcwd()
    if lead < 6:                                                                           # the six-day forecast exists only for this step
        s1 = signal(sizes(models, cat, lead + 1, D)[0])                                    # same evening, issued yesterday
        if stations: os.chdir(stations); s1s = signal(sizes(models, cat, lead + 1, D)[0]); os.chdir(here)
        n1 = near_mean(s1s if stations else s1, own=not stations); X += [s1, np.where(np.isnan(n1), s, n1)]
        if lead < 5: X.append(signal(sizes(models, cat, lead + 2, D)[0]))                   # same evening, issued two days ago
    return np.column_stack(X), ok
def forecast(models, key, D, stations=None):
    X, ok = inputs(models, key[:-1], int(key[-1]), D, stations); mu, sd, lr = model(models, 'ladder')['last'][key]
    return lr.predict_proba((X - mu) / sd)[:, 1], ok
if __name__ == '__main__':
    work, models, key, D, out = sys.argv[1], os.path.abspath(sys.argv[2]), sys.argv[3], dtm.date.fromisoformat(sys.argv[4]), os.path.abspath(sys.argv[5]); st = os.path.abspath(sys.argv[6]) if len(sys.argv) > 6 else None
    os.chdir(work); p, ok = forecast(models, key, D, st); ST = pd.read_csv('stations.csv'); os.makedirs(os.path.dirname(out), exist_ok=True)
    pd.DataFrame({'sid': ST.sid, 'lat': ST.lat, 'lon': ST.lon, 'p': np.round(p, 4)})[ok].to_csv(out, index=False); print(key, D, 'places', int(ok.sum()), 'max chance', round(float(p[ok].max()), 3))
