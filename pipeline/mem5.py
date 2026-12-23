# Harrington Weather - the newer last steps of the one-day cold forecast: the same forecast at the stations around, and how far NOAA's HRRR was off at each
# station in the last weeks (only days that were over before the run). Design: Michael Hugh Harrington. Patent Pending. Measured values only.
# Usage (in the work folder, after live5.py wrote its forecast with KEEP=1):
#   python mem5.py window <YYYY-MM-DD>                       the past days whose HRRR runs are needed
#   python mem5.py cold <YYYY-MM-DD> <model.joblib> <out.csv>
import datetime as dtm, hashlib, json, os, sys, numpy as np, pandas as pd, joblib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from patch5 import FIVE
sys.path.insert(0, FIVE); from wxcalc import heat_index, wind_chill
BACK = 90; TAU = (5.0, 25.0)
def logit(p): p = np.clip(np.asarray(p, np.float32), 1e-6, 1 - 1e-6); return np.log(p / (1 - p)).astype(np.float32)
def KF(k): return (k - 273.15) * 1.8 + 32
def refs(folder, day, lay):
    f = f'{folder}/{day:%Y%m%d}.npy'
    if not os.path.exists(f): return None
    H = np.load(f, allow_pickle=False); C = {hn: 4 * k + 1 for k, hn in enumerate(lay)}; HH = [h for h in range(12, 19) if (h, 'T2') in C]; T = np.stack([KF(H[:, C[(h, 'T2')]]) for h in HH]); W = np.stack([H[:, C[(h, 'WSPD')]] * 2.23694 for h in HH])
    return {'wcmin': wind_chill(T, W).min(0), 'tmin': T.min(0)}
def memory(day, now, past, obs):
    """now: today's HRRR values; past[d]: the HRRR values of day d; obs[name][d]: what was reported. Columns as in race/five/improve1.py"""
    F = []; ns = len(now['tmin'])
    for k in ('wcmin', 'tmin'):
        F.append(now[k])
        for tau in TAU:
            a = np.exp(-1 / tau); n = d_ = np.zeros(ns)
            for b in range(BACK, 0, -1):
                x = day - dtm.timedelta(days=b); e = obs[k][x] - past[x][k] if x in past else np.full(ns, np.nan); n = n * a + np.nan_to_num(e); d_ = d_ * a + ~np.isnan(e)
            v = n / (d_ + 1.0); F += [v, now[k] + v]
    return np.nan_to_num(np.column_stack(F).astype(np.float32), nan=0.0)
def rings(s, ST):
    la, lo = np.radians(ST.lat.values), np.radians(ST.lon.values); dlo = lo - lo[:, None]; D = 3959 * 2 * np.arcsin(np.sqrt(np.clip(np.sin((la[:, None] - la) / 2) ** 2 + np.cos(la[:, None]) * np.cos(la) * np.sin(dlo / 2) ** 2, 0, 1)))
    B = np.degrees(np.arctan2(np.sin(dlo) * np.cos(la), np.cos(la[:, None]) * np.sin(la) - np.sin(la[:, None]) * np.cos(la) * np.cos(dlo))) % 360; ok = ~np.isnan(s); out = []
    for m in ((D > 0) & (D <= 100), (D > 100) & (D <= 220), (D > 0) & (D <= 250) & (B > 200) & (B < 340), (D > 0) & (D <= 250) & (B > 20) & (B < 160)):
        w = m.astype(np.float32); n = w @ ok.astype(np.float32); v = np.where(n > 0, w @ np.nan_to_num(s) / np.maximum(n, 1), np.nan); out.append(np.where(np.isnan(v), s, v))
    return np.column_stack(out)
def finish(M, cx, s, regime, mon, mem, ST, near=None):
    RG = rings(s, ST) if near is None else near; n = len(s); X = np.column_stack([cx, RG, regime, ST.elev.values, ST.lat.values, ST.lon.values, mon, mem]).astype(np.float32)
    mu, sd, lr = M['last']; Z = np.nan_to_num(np.column_stack([cx, RG, logit(M['tree'].predict_proba(X)[:, 1]), mem])); return lr.predict_proba((Z - mu) / sd)[:, 1]
if __name__ == '__main__':
    day = dtm.date.fromisoformat(sys.argv[2])
    if sys.argv[1] == 'window': print(','.join(str(day - dtm.timedelta(days=b)) for b in range(1, BACK + 1) if (day - dtm.timedelta(days=b)).month in (10, 11, 12, 1, 2, 3, 4))); sys.exit()
    path, out = sys.argv[3], sys.argv[4]
    if hashlib.sha256(open(path, 'rb').read()).hexdigest() != open(path + '.sha256').read().split()[0].lower(): sys.exit(f'model file {path} does not match its recorded SHA-256; not loading it')
    M = joblib.load(path); ST = pd.read_csv('stations.csv'); z = np.load(f'five_{sys.argv[1]}_{day:%Y%m%d}.npz'); L = lambda n: [tuple(x) for x in json.load(open(f'hrrr_{n}_layout.json'))]
    now = refs('hrrr_night', day, L('night')); lay = L('nightmem'); past = {}
    for b in range(1, BACK + 1): r = refs('hrrr_nightmem', day - dtm.timedelta(days=b), lay); past.update({day - dtm.timedelta(days=b): r} if r else {})
    O = np.load(f'obs_{day:%Y%m%d}.npz'); n = len(O['tmin']); obs = {k: {day - dtm.timedelta(days=n - 1 - i): O[k][i] for i in range(n)} for k in ('wcmin', 'tmin')}
    if n < BACK + 1 or sum(x.month >= 10 or x.month <= 4 for x in past) < 0.8 * min(BACK, (day - dtm.date(day.year if day.month >= 10 else day.year - 1, 10, 1)).days): sys.exit('station memory: too few past days; the forecast without it stays')
    s = z['s'].astype(np.float32); s[~z['ok']] = np.nan; p = finish(M, z['cx'], np.where(z['ok'], s, 0), z['regime'], z['mon'], memory(day, now, past, obs), ST, rings(s, ST)); ok = z['ok']
    pd.DataFrame({'sid': ST.sid, 'lat': ST.lat, 'lon': ST.lon, 'p': np.round(p, 4)})[ok].to_csv(out, index=False); print(sys.argv[1], day, 'with station memory: past days', len(past), 'max chance', round(float(p[ok].max()), 3))
