# Harrington Weather - the one-day cold forecast of 24 Dec 2026: stations around, station memory, tilted fronts, the ingredients a forecaster looks at, the multi-gradient
# analysis (boundaries, wind currents, change, combinations) and biomes (the land around each station). NOAA HRRR 18 UTC run as issued. Idea and design: Michael Hugh
# Harrington. Patent Pending. Measured values only. Same steps as race/multi/freeze_full.py, with its frozen trees and last step.
# Usage (in the work folder, after mem5.py, front.py and "ingr_live.py fetch . <day> ingr|multi"):  python station_full_live.py cold <YYYY-MM-DD> <model.joblib> <out.csv>
import datetime as dtm, hashlib, json, os, sys, numpy as np, pandas as pd, joblib
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import mem5; from mem5 import rings, logit, refs, memory, BACK; from plain_trees import chance
cat, day, path, out = sys.argv[1], dtm.date.fromisoformat(sys.argv[2]), sys.argv[3], sys.argv[4]
if hashlib.sha256(open(path, 'rb').read()).hexdigest() != open(path + '.sha256').read().split()[0].lower(): sys.exit(f'model file {path} does not match its recorded SHA-256; not loading it')
M = joblib.load(path); assert M['cat'] == cat; ST = pd.read_csv('stations.csv'); z = np.load(f'five_{cat}_{day:%Y%m%d}.npz'); g = lambda k: np.load(f'{k}/{day:%Y%m%d}.npy', allow_pickle=False); FX, FI, FM = g('fr'), g('ingr')[:, M['kI']], g('multi'); BIO = np.load(os.path.join(HERE, '..', 'race', 'world', 'biome.npz'))['X']
assert FX.shape == (len(ST), M['nf']) and len(BIO) == len(ST); L = lambda n: [tuple(x) for x in json.load(open(f'hrrr_{n}_layout.json'))]; now = refs('hrrr_night', day, L('night')); lay = L('nightmem'); past = {}
for b in range(1, BACK + 1): r = refs('hrrr_nightmem', day - dtm.timedelta(days=b), lay); past.update({day - dtm.timedelta(days=b): r} if r else {})
O = np.load(f'obs_{day:%Y%m%d}.npz'); n = len(O['tmin']); obs = {k: {day - dtm.timedelta(days=n - 1 - i): O[k][i] for i in range(n)} for k in ('wcmin', 'tmin')}
if n < BACK + 1 or len(past) < 0.8 * min(BACK, (day - dtm.date(day.year if day.month >= 10 else day.year - 1, 10, 1)).days): sys.exit('station memory: too few past days; the forecast without these steps stays')
ok = z['ok']; s = z['s'].astype(np.float32); s[~ok] = np.nan; cx = z['cx']; RG = rings(s, ST); MEM = memory(day, now, past, obs); assert MEM.shape[1] == M['nmem']; one = lambda k, X: logit(M[k].predict_proba(X)[:, 1]); mu, sd, co, b = M['last']
B = np.column_stack([cx, RG, z['regime'], ST.elev.values, ST.lat.values, ST.lon.values, z['mon']]).astype(np.float32); BF = np.column_stack([B, FX]).astype(np.float32); hx = logit(chance(M['extra'], np.column_stack([BF, MEM, FI, FM, BIO])))
X = np.nan_to_num(np.column_stack([cx, RG, one('front', BF), one('plain', B), one('mem', np.column_stack([B, MEM]).astype(np.float32)), MEM, hx])); p = 1 / (1 + np.exp(-(((X - mu) / sd) @ co + b)))
pd.DataFrame({'sid': ST.sid, 'lat': ST.lat, 'lon': ST.lon, 'p': np.round(p, 4)})[ok].to_csv(out, index=False); print(cat, day, 'with fronts, ingredients, multi-gradient analysis and biomes; past days', len(past), 'max chance', round(float(p[ok].max()), 3))
