# Harrington Weather - the one-day freezing-rain forecast with tilted fronts: where the front sits near the ground and at 925, 850 and 700 mb, how it leans and
# moves, and the winds and temperatures around it (race/front/front.py). Idea and design: Michael Hugh Harrington. Patent Pending. Measured model fields only.
# Usage (in the work folder, after live5.py with KEEP=1 and front.py):  python front_live.py ice <YYYY-MM-DD> <model.joblib> <out.csv>
import datetime as dtm, hashlib, os, sys, numpy as np, pandas as pd, joblib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from mem5 import rings, logit
def finish(M, cx, s, regime, mon, FX, ST, RG=None):
    RG = rings(s, ST) if RG is None else RG; B = np.column_stack([cx, RG, regime, ST.elev.values, ST.lat.values, ST.lon.values, mon]).astype(np.float32); mu, sd, lr = M['last']
    Z = np.nan_to_num(np.column_stack([cx, RG, logit(M['front'].predict_proba(np.column_stack([B, FX]))[:, 1]), logit(M['plain'].predict_proba(B)[:, 1])])); return lr.predict_proba((Z - mu) / sd)[:, 1]
if __name__ == '__main__':
    cat, day, path, out = sys.argv[1], dtm.date.fromisoformat(sys.argv[2]), sys.argv[3], sys.argv[4]
    if hashlib.sha256(open(path, 'rb').read()).hexdigest() != open(path + '.sha256').read().split()[0].lower(): sys.exit(f'model file {path} does not match its recorded SHA-256; not loading it')
    M = joblib.load(path); ST = pd.read_csv('stations.csv'); z = np.load(f'five_{cat}_{day:%Y%m%d}.npz'); f = f'fr/{day:%Y%m%d}.npy'
    if M['cat'] != cat: sys.exit('model is for a different forecast')
    if not os.path.exists(f): sys.exit('no front measurements; the forecast without them stays')
    FX = np.load(f, allow_pickle=False); assert FX.shape == (len(ST), M['nf']); ok = z['ok']; s = z['s'].astype(np.float32); s[~ok] = np.nan
    p = finish(M, z['cx'], s, z['regime'], z['mon'], FX, ST); pd.DataFrame({'sid': ST.sid, 'lat': ST.lat, 'lon': ST.lon, 'p': np.round(p, 4)})[ok].to_csv(out, index=False); print(cat, day, 'with tilted fronts, max chance', round(float(p[ok].max()), 3))
