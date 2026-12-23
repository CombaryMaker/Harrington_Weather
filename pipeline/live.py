# Harrington Weather - tonight's Harrington forecast from the frozen race model.
# Design: Michael Hugh Harrington (Sets, cascades, multi-line, multi-size Complexity). Patent Pending.
# Measured model outputs only. Usage (inside a work folder with stations.csv and hrrr_<cat>/<YYYYMMDD>.npy):
#   python live.py <cat> <YYYY-MM-DD> <model.joblib> <out.csv> [check]
# With "check", the day must be in the model's 2025 check set; the script compares its forecast with the race's own.
import sys, os, time, datetime as dtm
import numpy as np, pandas as pd, joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from patch import live_fragments
from clim_at import clim_at

cat, day, model_path, out_csv = sys.argv[1], dtm.date.fromisoformat(sys.argv[2]), sys.argv[3], sys.argv[4]
check = len(sys.argv) > 5 and sys.argv[5] == 'check'
# Integrity: the model file must match the SHA-256 recorded beside it when it was frozen, or it is not loaded.
import hashlib
want = open(model_path + '.sha256').read().split()[0].lower()
got = hashlib.sha256(open(model_path, 'rb').read()).hexdigest()
if got != want: sys.exit(f'model file {model_path} does not match its recorded SHA-256; not loading it')
M = joblib.load(model_path)
if M.get('cat') != cat: sys.exit('model is for a different category')
ST = pd.read_csv('stations.csv'); NS = len(ST)
f = f'hrrr_{cat}/{day:%Y%m%d}.npy'
if not os.path.exists(f): sys.exit(f'no HRRR inputs for {day}: {f}')
H = np.load(f, allow_pickle=False)[None].astype(np.float32)
# Complete inputs only: if any HRRR field is missing for every station, no forecast is made (the app then shows NOAA).
if not check and np.isnan(H[0]).all(0).any(): sys.exit(f'incomplete HRRR inputs for {day}; no forecast made')
t0 = time.time()
g = dict(np=np, pd=pd, dtm=dtm, LogisticRegression=LogisticRegression, HistGradientBoostingClassifier=HistGradientBoostingClassifier,
         roc_auc_score=roc_auc_score, ST=ST, NS=NS, H=H, days=[day], D=1, _M=M,
         log=lambda *a: print(*a, flush=True),
         logit=lambda p: np.log(np.clip(np.asarray(p, np.float32), 1e-6, 1 - 1e-6) / (1 - np.clip(np.asarray(p, np.float32), 1e-6, 1 - 1e-6))).astype(np.float32))
pre, frag = live_fragments(cat)
di = np.zeros(NS, int); si = np.arange(NS)
g.update(SMOKE=False, os=os, di=di, si=si, N=NS, yr=np.full(NS, day.year), mon=np.full(NS, day.month), tr=np.zeros(NS, bool), te=np.zeros(NS, bool),
         y=np.zeros(NS, bool))
g['clim'] = clim_at(M['CLIM'], g['mon'], si).astype(np.float32); g['lc'] = np.log(g['clim'] + 1e-4).astype(np.float32)
exec(pre, g)
exec(compile(frag, f'race/{cat}/{cat}_rt.py (live)', 'exec'), g)
assert g['_IO'][0] == len(M['oof']) and g['_IS'][0] == len(M['sets']), 'frozen model and race script are out of step'
mu, sd, lr = M['ours']
p = lr.predict_proba((np.nan_to_num(np.asarray(g['cx'], np.float32)) - mu) / sd)[:, 1].astype(np.float32)
ok = ~np.isnan(H[0]).all(1)   # stations with HRRR inputs
os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
pd.DataFrame({'sid': ST.sid, 'lat': ST.lat, 'lon': ST.lon, 'p': np.round(p, 4)})[ok].to_csv(out_csv, index=False)
print(cat, day, 'stations', int(ok.sum()), 'max chance', round(float(p[ok].max()), 3), round(time.time() - t0, 1), 's')
if check:
    c = M['check']; m = c['day'] == str(day)
    diff = np.abs(p[c['sid'][m]] - c['p'][m])
    print('CHECK vs race forecast for', day, 'stations', int(m.sum()), 'max difference', float(diff.max()) if m.any() else None)
    if m.any() and diff.max() > 1e-5: sys.exit('live forecast does not match the race model')
