# Harrington Weather - today's Harrington hail or severe wind forecast from the frozen race model.
# Design: Michael Hugh Harrington (Sets, cascades, multi-line, multi-size Complexity). Patent Pending.
# Measured model outputs only. The forecast is the chance of at least one report in each 2.5-degree area during the
# convective day (12 UTC to 12 UTC): hail of 1 inch or more, or severe thunderstorm wind (50 kt / 58 mph or damage).
#
# Usage: python live_storm.py <hail|wind> <YYYY-MM-DD> <model.joblib> <out.csv> [check]
#   run inside <work>/hail (for hail) or <work>/wind (for wind); the HRRR inputs for the day are read from
#   <work>/hail/hrrr_rt, hrrr_cells and hrrr_fine, exactly as the race scripts read them.
# With "check", the day must be in the model's 2025 check set; the script compares its forecast with the race's own.
import sys, os, gc, io, time, glob, zipfile, hashlib, datetime as dtm
import numpy as np, pandas as pd, joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from patch import storm_live_fragments

cat, day, model_path, out_csv = sys.argv[1], dtm.date.fromisoformat(sys.argv[2]), sys.argv[3], sys.argv[4]
check = len(sys.argv) > 5 and sys.argv[5] == 'check'
# Integrity: the model file must match the SHA-256 recorded beside it when it was frozen, or it is not loaded.
want = open(model_path + '.sha256').read().split()[0].lower()
if hashlib.sha256(open(model_path, 'rb').read()).hexdigest() != want: sys.exit(f'model file {model_path} does not match its recorded SHA-256; not loading it')
M_ = joblib.load(model_path)
if M_.get('cat') != cat: sys.exit('model is for a different category')
t0 = time.time(); ds = f'{day:%Y-%m-%d}'
NY, NX, FY, FX = 15, 27, 71, 131
lat, lon, M = M_['lat'], M_['lon'], M_['M']
days = np.array([ds]); D = 1
dd, yy, xx = [a.astype(np.int32) for a in np.nonzero(np.broadcast_to(M, (D, NY, NX)))]; N = len(dd)
g = dict(np=np, pd=pd, os=os, gc=gc, io=io, time=time, glob=glob, zipfile=zipfile, dtm=dtm,
         LogisticRegression=LogisticRegression, HistGradientBoostingClassifier=HistGradientBoostingClassifier,
         roc_auc_score=lambda *a, **k: float('nan'),          # nothing is scored in a live forecast
         log=lambda *a: None, t0=t0, rng=np.random.default_rng(0), _M=M_,
         logit=lambda p: np.log(np.clip(np.asarray(p, np.float32), 1e-6, 1 - 1e-6) / (1 - np.clip(np.asarray(p, np.float32), 1e-6, 1 - 1e-6))).astype(np.float32),
         NY=NY, NX=NX, FY=FY, FX=FX, lat=lat, lon=lon, M=M, days=days, D=D, dmap={ds: 0},
         yrd=np.array([day.year]), mond=np.array([day.month]), dd=dd, yy=yy, xx=xx, N=N,
         yr=np.full(N, day.year), mon=np.full(N, day.month),
         # no reports are used: the frozen design has no yesterday's reports, and truth is not needed to forecast
         Yc=np.zeros((D, NY, NX), bool), Ysc=np.zeros((D, NY, NX), bool), Yf=np.zeros((D, FY, FX), bool), Ysf=np.zeros((D, FY, FX), bool),
         y=np.zeros(N, bool), ys=np.zeros(N, bool),
         cl1=M_['cl1'], cl2=M_['cl2'], qf=M_['qf'], qs=M_['qs'], SMOKE=False,
         tr=np.zeros(N, bool), va=np.zeros(N, bool), te=np.zeros(N, bool), fin=np.zeros(N, bool))
F = storm_live_fragments(cat); src = f'race/{cat} (live)'
def run(name): exec(compile(F[name], f'{src}: {name}', 'exec'), g)
# Complete inputs only: a live forecast is made only when every piece of the day's HRRR 11 UTC inputs is present
# (both snapshots, all 17 storm-forecast hours, both fine-square fields). Otherwise the app shows NOAA.
base = '.' if cat == 'hail' else '../hail'; dn = f'{day:%Y%m%d}'
def complete():
    try:
        z = np.load(f'{base}/hrrr_rt/{dn}.npz', allow_pickle=False); c = np.load(f'{base}/hrrr_cells/{dn}.npy', allow_pickle=False); f = np.load(f'{base}/hrrr_fine/{dn}.npy', allow_pickle=False)
    except OSError: return False
    cells = c[:, :, :, M.ravel()]                               # the hail-prone areas only
    return not (np.isnan(z['cm'][:, :, M.ravel()]).all((1, 2)).any() or np.isnan(cells[:, :, 0, :]).all(2).any() or np.isnan(f[:, 0, :]).all(1).any())
if not check and not complete(): sys.exit(f'incomplete HRRR inputs for {ds}; no forecast made')
run('clim'); run('inputs')
if not (g['rt_ok'][0] and g['hr_ok'][0]): sys.exit(f'incomplete HRRR inputs for {ds}; no forecast made')
run('regime'); run('helpers'); run('fine')
Xf = g['Xf']
if len(Xf) == 0: sys.exit(f'no fine-square inputs for {ds}; no forecast made')
tag = M_['tags'][0]                                            # '1in' hail, 'any' severe wind: the race wins shown in the app
pf = M_['fine'][0].predict_proba(Xf)[:, 1].astype(np.float32)
g.update(tag=tag, tgt=g['y'], cl=g['climp'], PF={tag: pf})
run('combine')
assert g['_IO'][0] == len(M_['oof']) // 2 and g['_IS'][0] == len(M_['sets']) // 2, 'frozen model and race script are out of step'
mu, sd, lr = M_['ours'][0]
p = lr.predict_proba((np.nan_to_num(np.asarray(g['cxa'], np.float32)) - mu) / sd)[:, 1].astype(np.float32)
la = np.asarray(lat, float)[yy]; lo = ((np.asarray(lon, float)[xx] + 180) % 360) - 180
os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
pd.DataFrame({'lat0': la - 1.25, 'lon0': lo - 1.25, 'lat1': la + 1.25, 'lon1': lo + 1.25, 'p': np.round(p, 4)}).to_csv(out_csv, index=False)
print(cat, ds, 'areas', N, 'max chance', round(float(p.max()), 3), round(time.time() - t0, 1), 's')
if check:
    c = M_['check']; m = c['day'] == ds; cell = yy * 27 + xx
    assert m.sum() == N and (c['cell'][m] == cell).all(), 'check rows do not line up'
    diff = np.abs(p - c['p'][tag][m])
    print('CHECK vs race forecast for', ds, 'areas', int(m.sum()), 'max difference', float(diff.max()))
    if diff.max() > 1e-5: sys.exit('live forecast does not match the race model')
