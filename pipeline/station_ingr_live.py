# Harrington Weather - the one-day freezing-rain forecast with tilted fronts and the ingredients a forecaster looks at (rising air, moisture supply, wind blowing uphill,
# wet-bulb temperatures and melting layers by height, the snow-growth zone, the flow aloft). NOAA HRRR 18 UTC run as issued. Michael Hugh Harrington. Patent Pending.
# Usage (in the work folder, after front_live.py and "ingr_live.py fetch . <day> ingr"):  python station_ingr_live.py ice <YYYY-MM-DD> <model.joblib> <out.csv>
import datetime as dtm, hashlib, os, sys, numpy as np, pandas as pd, joblib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from mem5 import rings, logit; from plain_trees import chance
cat, day, path, out = sys.argv[1], dtm.date.fromisoformat(sys.argv[2]), sys.argv[3], sys.argv[4]
if hashlib.sha256(open(path, 'rb').read()).hexdigest() != open(path + '.sha256').read().split()[0].lower(): sys.exit(f'model file {path} does not match its recorded SHA-256; not loading it')
M = joblib.load(path); assert M['cat'] == cat; ST = pd.read_csv('stations.csv'); z = np.load(f'five_{cat}_{day:%Y%m%d}.npz'); FX = np.load(f'fr/{day:%Y%m%d}.npy', allow_pickle=False); FI = np.load(f'ingr/{day:%Y%m%d}.npy', allow_pickle=False)[:, M['kI']]
assert FX.shape == (len(ST), M['nf']); ok = z['ok']; s = z['s'].astype(np.float32); s[~ok] = np.nan; cx = z['cx']; RG = rings(s, ST); lg = lambda p: logit(p)
B = np.column_stack([cx, RG, z['regime'], ST.elev.values, ST.lat.values, ST.lon.values, z['mon']]).astype(np.float32); B2 = np.column_stack([B, FX]).astype(np.float32); mu, sd, co, b = M['last']
X = np.nan_to_num(np.column_stack([cx, RG, lg(M['front'].predict_proba(B2)[:, 1]), lg(M['plain'].predict_proba(B)[:, 1]), lg(chance(M['extra'], np.column_stack([B2, FI])))])); p = 1 / (1 + np.exp(-(((X - mu) / sd) @ co + b)))
pd.DataFrame({'sid': ST.sid, 'lat': ST.lat, 'lon': ST.lon, 'p': np.round(p, 4)})[ok].to_csv(out, index=False); print(cat, day, 'with tilted fronts and the ingredients, max chance', round(float(p[ok].max()), 3))
