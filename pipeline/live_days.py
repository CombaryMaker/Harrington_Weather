# Harrington Weather - a two- or three-day Harrington forecast from the frozen race model.
# Design: Michael Hugh Harrington (Sets, cascades, multi-line, multi-size Complexity). Patent Pending. Measured model outputs only.
# Usage (inside a work folder with stations.csv and the files of fetch_days.py):
#   python live_days.py <snow2|rain2|snow3|rain3> <YYYY-MM-DD of the evening> <model.joblib> <out.csv> [check]
# With "check", the day must be in the model's 2025 check set; the forecast is compared with the one of the freeze.
import sys, os, time, hashlib, datetime as dtm
import numpy as np, pandas as pd, joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from patch_days import live_fragments, SETS
from clim_at import clim_at
key, day, model_path, out_csv = sys.argv[1], dtm.date.fromisoformat(sys.argv[2]), sys.argv[3], sys.argv[4]
check = len(sys.argv) > 5 and sys.argv[5] == 'check'
# Integrity: the model file must match the SHA-256 recorded beside it when it was frozen, or it is not loaded.
if hashlib.sha256(open(model_path, 'rb').read()).hexdigest() != open(model_path + '.sha256').read().split()[0].lower():
    sys.exit(f'model file {model_path} does not match its recorded SHA-256; not loading it')
M = joblib.load(model_path)
if M.get('cat') != key: sys.exit('model is for a different forecast')
cat, lead = SETS[key]
ST = pd.read_csv('stations.csv'); NS = len(ST); f = f"day{lead}/{'hrrr' if lead == 2 else 'gfs'}_{cat}/{day:%Y%m%d}.npy"
if not os.path.exists(f): sys.exit(f'no inputs for {day}: {f}')
H = np.load(f, allow_pickle=False)[None].astype(np.float32)
# Complete inputs only: if any field is missing for every station, no forecast is made (the app then shows NOAA).
if not check and np.isnan(H[0]).all(0).any(): sys.exit(f'incomplete inputs for {day}; no forecast made')
t0 = time.time(); clip = lambda p: np.clip(np.asarray(p, np.float32), 1e-6, 1 - 1e-6)
di = np.zeros(NS, int); si = np.arange(NS); mon = np.full(NS, day.month)
g = dict(np=np, pd=pd, dtm=dtm, os=os, LogisticRegression=LogisticRegression, HistGradientBoostingClassifier=HistGradientBoostingClassifier,
         roc_auc_score=roc_auc_score, ST=ST, NS=NS, H=H, days=[day], D=1, N=NS, _M=M, di=di, si=si, mon=mon, yr=np.full(NS, day.year), yf=np.full(NS, day.year),
         tr=np.zeros(NS, bool), te=np.zeros(NS, bool), y=np.zeros(NS, bool), log=lambda *a: print(*a, flush=True), logit=lambda p: np.log(clip(p) / (1 - clip(p))).astype(np.float32))
g['clim'] = clim_at(M['CLIM'], mon, si).astype(np.float32); g['lc'] = np.log(g['clim'] + 1e-4).astype(np.float32)
pre, frag = live_fragments(key)
exec(pre, g); exec(compile(frag, f'race/days/{key} (live)', 'exec'), g)
assert g['_IO'][0] == len(M['oof']) and g['_IS'][0] == len(M['sets']), 'frozen model and race script are out of step'
mu, sd, lr = M['ours']
p = lr.predict_proba((np.nan_to_num(np.asarray(g['cx'], np.float32)) - mu) / sd)[:, 1].astype(np.float32)
ok = ~np.isnan(H[0]).all(1)
os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
pd.DataFrame({'sid': ST.sid, 'lat': ST.lat, 'lon': ST.lon, 'p': np.round(p, 4)})[ok].to_csv(out_csv, index=False)
print(key, day, 'stations', int(ok.sum()), 'max chance', round(float(p[ok].max()), 3), round(time.time() - t0, 1), 's')
if check:
    c = M['check']; m = c['day'] == str(day); diff = np.abs(p[c['sid'][m]] - c['p'][m])
    print('CHECK vs the freeze for', day, 'stations', int(m.sum()), 'max difference', float(diff.max()) if m.any() else None)
    if not m.any() or diff.max() > 1e-5: sys.exit('live forecast does not match the race model')
