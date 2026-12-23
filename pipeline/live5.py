# Harrington Weather - the day's Harrington forecast for thunderstorms, humidity, cold or freezing rain, from the frozen
# race model. Design: Michael Hugh Harrington (Sets, cascades, multi-line, multi-size Complexity). Patent Pending.
# Measured model outputs only. Usage (inside a work folder with stations.csv, hrrr_<set>/<YYYYMMDD>.npy with its layout
# file, and obs_<YYYYMMDD>.npz from obs5.py):
#   python live5.py <thunder|humid|cold|ice> <YYYY-MM-DD> <model.joblib> <out.csv> [check]
# With "check", the day must be in the model's 2025 check set; the script compares its forecast with the race's own.
import sys, os, time, json, hashlib, datetime as dtm
import numpy as np, pandas as pd, joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from patch5 import live_fragments, RACES, FIVE
sys.path.insert(0, FIVE)
from wxcalc import heat_index, wind_chill

cat, day, model_path, out_csv = sys.argv[1], dtm.date.fromisoformat(sys.argv[2]), sys.argv[3], sys.argv[4]
check = len(sys.argv) > 5 and sys.argv[5] == 'check'
script, target, hset, months = RACES[cat]
if day.month not in months: sys.exit(f'{cat} was raced for months {months} only; no forecast made for {day}')
# Integrity: the model file must match the SHA-256 recorded beside it when it was frozen, or it is not loaded.
want = open(model_path + '.sha256').read().split()[0].lower()
if hashlib.sha256(open(model_path, 'rb').read()).hexdigest() != want: sys.exit(f'model file {model_path} does not match its recorded SHA-256; not loading it')
M = joblib.load(model_path)
if M.get('cat') != cat: sys.exit('model is for a different category')
ST = pd.read_csv('stations.csv'); NS = len(ST)
LAY = [tuple(x) for x in json.load(open(f'hrrr_{hset}_layout.json'))]
if LAY != [tuple(x) for x in M['layout']]: sys.exit('the HRRR input layout is not the one the model was frozen with')
COL = {hn: 4 * k for k, hn in enumerate(LAY)}
f = f'hrrr_{hset}/{day:%Y%m%d}.npy'
if not os.path.exists(f): sys.exit(f'no HRRR inputs for {day}: {f}')
H = np.load(f, allow_pickle=False)[None].astype(np.float32)
# Complete inputs only: if any HRRR field is missing for every station, no forecast is made (the app then shows NOAA).
if not check and np.isnan(H[0]).all(0).any(): sys.exit(f'incomplete HRRR inputs for {day}; no forecast made')
OB = np.load(f'obs_{day:%Y%m%d}.npz'); TA = {k: OB[k] for k in OB.files}
ti = np.array([len(TA['tmax']) - 1])      # the last row is day d, the rows before it d-1, d-2, ... (the heat forecast's file reaches further back)
# The station-report line needs yesterday's reports: without them for at least half of the stations no forecast is made.
if not check and np.isfinite(TA['tmax'][-2]).sum() < NS // 2: sys.exit(f'station reports missing for {day}; no forecast made')
t0 = time.time()
di = np.zeros(NS, int); si = np.arange(NS); Z = np.zeros(NS, bool)
os.environ['RESUME'] = '1'; os.environ.pop('OBS', None)                        # nothing is fitted or saved here
g = dict(np=np, pd=pd, os=os, dtm=dtm, json=json, LogisticRegression=LogisticRegression, HistGradientBoostingClassifier=HistGradientBoostingClassifier,
         roc_auc_score=roc_auc_score, heat_index=heat_index, wind_chill=wind_chill, ST=ST, NS=NS, H=H, COL=COL, LAY=LAY, days=[day], D=1, _M=M,
         TARGET=target, SET=hset, TAG=f'live_{cat}', THR=float({'heat': 100.0, 'humid': 70.0, 'cold': 0.0}.get(target, 0)), TA=TA, ti=ti,
         di=di, si=si, N=NS, yr=np.full(NS, day.year), mon=np.full(NS, day.month), tr=Z.copy(), va=Z.copy(), te=Z.copy(), fin=Z.copy(), y=Z.copy(),
         CLIM=M['CLIM'], log=lambda *a: print(*a, flush=True),
         logit=lambda p: np.log(np.clip(np.asarray(p, np.float32), 1e-6, 1 - 1e-6) / (1 - np.clip(np.asarray(p, np.float32), 1e-6, 1 - 1e-6))).astype(np.float32))
pre, frag = live_fragments(cat)
exec(compile(pre, f'race/five/{script} (inputs, live)', 'exec'), g)
exec(compile(frag, f'race/five/{script} (models, live)', 'exec'), g)
assert g['_IO'][0] == len(M['oof']) and g['_IS'][0] == len(M['sets']), 'frozen model and race script are out of step'
mu, sd, lr = M['ours']
p = lr.predict_proba((np.nan_to_num(np.asarray(g['cx'], np.float32)) - mu) / sd)[:, 1].astype(np.float32)
ok = ~np.isnan(H[0]).all(1)   # stations with HRRR inputs
os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
pd.DataFrame({'sid': ST.sid, 'lat': ST.lat, 'lon': ST.lon, 'p': np.round(p, 4)})[ok].to_csv(out_csv, index=False)
if os.environ.get('KEEP'): np.savez(f'five_{cat}_{day:%Y%m%d}.npz', cx=np.asarray(g['cx'], np.float32), s=np.mean([g['logit'](g['PS'][q]) for q in range(4)], 0), regime=np.asarray(g['regime'], np.float32), mon=g['mon'], ok=ok)   # for pipeline/mem5.py
print(cat, day, 'stations', int(ok.sum()), 'max chance', round(float(p[ok].max()), 3), round(time.time() - t0, 1), 's')
if check:
    c = M['check']; m = c['day'] == str(day)
    diff = np.abs(p[c['sid'][m]] - c['p'][m])
    print('CHECK vs race forecast for', day, 'stations', int(m.sum()), 'max difference', float(diff.max()) if m.any() else None)
    if m.any() and diff.max() > 1e-5: sys.exit('live forecast does not match the race model')
