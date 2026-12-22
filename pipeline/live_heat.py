# Harrington Weather - this afternoon's Harrington heat forecast (heat index of 100 F or more) from the frozen model of
# the heat race, version 2. Design: Michael Hugh Harrington (Sets, cascades, multi-line, multi-size Complexity).
# Patent Pending. Measured model outputs only.
# Usage (inside a work folder): python live_heat.py <YYYY-MM-DD> <model.joblib> <out.csv> [check]
#        python live_heat.py window <YYYY-MM-DD>     prints the days whose HRRR 12 UTC inputs that forecast needs
# The work folder holds, for forecast day d:
#   stations.csv
#   hrrr_pm/<day>.npy for d and the in-season days of the week before it (yesterday's misses and the 3- and 7-day misses)
#   hrrr_pm2/, hrrr_lag09/, hrrr_lag06/ <d>.npy (extra layers and hour 0 of the 12 UTC run; the 09 and 06 UTC runs)
#   obs_<d>.npz (NBACK = number of window days + 1) and morning_<d>.npz, from obs5.py
# With "check", the day must be in the model's 2025 check set; the forecast is made for the stations the race had rows
# for on that day and compared with the race's own.
import sys, os, time, json, hashlib, datetime as dtm, warnings
import numpy as np, pandas as pd, joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from patch5 import heat_live_fragments, FIVE
sys.path.insert(0, FIVE)
from wxcalc import heat_index
warnings.filterwarnings('ignore')

def window(day):
    """forecast day d and the days of the week before it that lie in the May-September season of the same year"""
    return [x for x in (day - dtm.timedelta(days=k) for k in range(7, -1, -1)) if 5 <= x.month <= 9 and x.year == day.year]

if __name__ == '__main__':
    if sys.argv[1] == 'window':          # prints the days whose HRRR 12 UTC inputs the forecast of <day> needs
        print(','.join(str(x) for x in window(dtm.date.fromisoformat(sys.argv[2])))); sys.exit()
    day, model_path, out_csv = dtm.date.fromisoformat(sys.argv[1]), sys.argv[2], sys.argv[3]
    check = len(sys.argv) > 4 and sys.argv[4] == 'check'
    if not 5 <= day.month <= 9: sys.exit(f'heat was raced for May to September only; no forecast made for {day}')
    # Integrity: the model file must match the SHA-256 recorded beside it when it was frozen, or it is not loaded.
    want = open(model_path + '.sha256').read().split()[0].lower()
    if hashlib.sha256(open(model_path, 'rb').read()).hexdigest() != want: sys.exit(f'model file {model_path} does not match its recorded SHA-256; not loading it')
    M = joblib.load(model_path)
    if M.get('cat') != 'heat': sys.exit('model is for a different category')
    ST = pd.read_csv('stations.csv'); NS = len(ST); days = window(day); D = len(days)
    def load(setname, which):
        lay = [tuple(x) for x in json.load(open(f'hrrr_{setname}_layout.json'))]
        if lay != [tuple(x) for x in M['layout'][setname]]: sys.exit(f'the HRRR input layout of {setname} is not the one the model was frozen with')
        A = np.full((D, NS, 4 * len(lay)), np.nan, np.float32)
        for i, x in enumerate(days):
            f = f'hrrr_{setname}/{x:%Y%m%d}.npy'
            if x in which and os.path.exists(f): A[i] = np.load(f, allow_pickle=False)
        return A, {hn: 4 * k for k, hn in enumerate(lay)}
    H, COL = load('pm', days); H2, COL2 = load('pm2', [day]); H9, COL9 = load('lag09', [day]); H6, COL6 = load('lag06', [day])
    # Complete inputs only: every HRRR field of the forecast day must be there for at least one station, in all four sets.
    for name, A in (('12 UTC run', H), ('its extra layers', H2), ('09 UTC run', H9), ('06 UTC run', H6)):
        if not check and np.isnan(A[-1]).all(0).any(): sys.exit(f'incomplete HRRR inputs for {day} ({name}); no forecast made')
    OB = np.load(f'obs_{day:%Y%m%d}.npz'); TA = {k: OB[k] for k in OB.files}; NB = len(TA['tmax']) - 1
    if NB < D: sys.exit('the station-report file does not reach back far enough')
    ti = np.array([NB - (day - x).days for x in days])
    MO = np.load(f'morning_{day:%Y%m%d}.npz'); MOR = {}
    for k in MO.files:
        MOR[k] = np.full((D, NS), np.nan, np.float32); MOR[k][-1] = MO[k][1]
        if D > 1 and (day - days[-2]).days == 1: MOR[k][-2] = MO[k][0]
    if not check and (np.isfinite(TA['tmax'][NB - 1]).sum() < NS // 2 or np.isfinite(MOR['td_last'][-1]).sum() < NS // 2):
        sys.exit(f'station reports missing for {day}; no forecast made')
    if check:        # the stations the race had rows for on this day (those that went on to report that afternoon)
        r = M['rows2025']; si = np.sort(r['sid'][r['day'] == str(day)]).astype(int)
        if not len(si): sys.exit(f'{day} is not a 2025 race day')
    else: si = np.arange(NS)
    N = len(si); di = np.full(N, D - 1); Z = np.zeros(N, bool); t0 = time.time()
    g = dict(np=np, pd=pd, os=os, dtm=dtm, json=json, LogisticRegression=LogisticRegression, HistGradientBoostingClassifier=HistGradientBoostingClassifier,
             roc_auc_score=roc_auc_score, heat_index=heat_index, ST=ST, NS=NS, days=days, D=D, _M=M, THR=100.0, TAG='live_heat', MODE='live',
             H=H, COL=COL, H2=H2, COL2=COL2, H9=H9, COL9=COL9, H6=H6, COL6=COL6, TA=TA, ti=ti, MOR=MOR,
             hr_ok=~np.isnan(H[:, :, COL[(12, 'T2')]]).all(1) & ~np.isnan(H[:, :, COL[(6, 'T2')]]).all(1),
             di=di, si=si, N=N, yr=np.full(N, day.year), mon=np.full(N, day.month), tr=Z.copy(), va=Z.copy(), te=Z.copy(), fin=Z.copy(), y=Z.copy(),
             CLIM=M['CLIM'], log=lambda *a: print(*a, flush=True),
             logit=lambda p: np.log(np.clip(np.asarray(p, np.float32), 1e-6, 1 - 1e-6) / (1 - np.clip(np.asarray(p, np.float32), 1e-6, 1 - 1e-6))).astype(np.float32))
    pre, names, build = heat_live_fragments()
    exec(compile(pre, 'race/five/heat2.py (inputs, live)', 'exec'), g)
    exec(compile(names, 'race/five/heat2.py (line names)', 'exec'), g)
    exec(compile(build, 'race/five/heat2.py (models, live)', 'exec'), g)
    # the line models, in the order the race fitted them: the station lines, then the nine lines of each size
    LP = {}; lc, elev, reg, sea, oof = g['lc'], g['elev'], g['reg'], g['sea'], g['oof']
    for k, v in g['station_lines']().items(): LP[f's|{k}'] = oof(np.column_stack([v, lc, elev, reg, sea]).astype(np.float32), g['y'])
    for q in range(4):
        for k, v in g['size_lines'](q).items(): LP[f'{q}|{k}'] = oof(np.column_stack([v, lc, elev, reg, sea]).astype(np.float32), g['y'])
    g['LP'] = LP
    cx, _ = g['build'](g['V1_SIZE'] + g['NEW_SIZE'], g['V1_ST'] + g['NEW_ST'], True)        # the chosen design: all lines and the second turn
    assert g['_IO'][0] == len(M['oof']) and g['_IS'][0] == len(M['sets']), 'frozen model and race script are out of step'
    mu, sd, lr = M['ours']
    p = lr.predict_proba((np.nan_to_num(np.asarray(cx, np.float32)) - mu) / sd)[:, 1].astype(np.float32)
    ok = ~np.isnan(H[-1][si]).all(1)
    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    pd.DataFrame({'sid': ST.sid.values[si], 'lat': ST.lat.values[si], 'lon': ST.lon.values[si], 'p': np.round(p, 4)})[ok].to_csv(out_csv, index=False)
    print('heat', day, 'stations', int(ok.sum()), 'max chance', round(float(p[ok].max()), 3), round(time.time() - t0, 1), 's')
    if check:
        c = M['check']; m = c['day'] == str(day); pos = {s: i for i, s in enumerate(si)}
        diff = np.abs(p[[pos[s] for s in c['sid'][m]]] - c['p'][m])
        print('CHECK vs race forecast for', day, 'stations', int(m.sum()), 'max difference', float(diff.max()) if m.any() else None)
        if m.any() and diff.max() > 1e-5: sys.exit('live forecast does not match the race model')
