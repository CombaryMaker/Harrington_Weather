# NOAA's extended station forecasts (12-hour periods) as inputs for scoring: guidance for one target and lead
import numpy as np, pandas as pd, glob, datetime as dtm, os, sys, warnings; warnings.filterwarnings('ignore')
from wxcalc import heat_index, wind_chill
c_ = np.column_stack
def lp(x): return np.log1p(np.maximum(x, 0))
ST = pd.read_csv('stations.csv'); NS = len(ST); sidx = {s: i for i, s in enumerate(ST.sid)}
F = ['tmp', 'dpt', 'wsp', 'p12', 'q12', 'psn', 'sn', 'nx']; O0 = dtm.date(2021, 1, 1).toordinal(); OD = dtm.date(2025, 12, 31).toordinal() - O0 + 1
def build(m, hour, lead):
    """12-hour forecasts valid at 00 UTC (end of day D) and 12 UTC (end of the night), as (day, station, 2, field); kept in a file"""
    fn = f'guid_{m}_{lead}.npy'
    if os.path.exists(fn): return np.load(fn)
    G = np.full((OD, NS, 2, len(F)), np.nan, np.float32); B = lead - 1; e0 = 24 - hour + 24 * B
    for f in glob.glob(f'{m}/K*_*.csv'):
        A = pd.read_csv(f, low_memory=False); s = f.split('/')[-1][1:4]
        if A.empty: continue
        rt = pd.to_datetime(A.runtime); ld = ((pd.to_datetime(A.ftime) - rt).dt.total_seconds() / 3600).round().astype(int).values
        src = ['tmp', 'dpt', 'wsp', 'p12', 'q12', 'psn'] + (['s12', 'txn'] if m == 'NBE' else ['snw', 'n_x']); v = c_([pd.to_numeric(A[c], errors='coerce') if c in A else np.full(len(A), np.nan) for c in src]).astype(np.float32)
        k = np.array([x.toordinal() for x in rt.dt.date]) + B - O0
        for a, L_ in enumerate((e0, e0 + 12)): w = (ld == L_) & (k >= 0) & (k < OD); G[k[w], sidx[s], a] = v[w]
    np.save(fn, G); return G
def feats(TG, m, lead, date, si):
    G = build(m, 12 if m == 'MEX' else 19, lead); k = date - O0; X8 = np.full((len(si), len(F)), np.nan, np.float32); w = (k >= 0) & (k < OD); X8[w] = G[k[w], si[w], 1 if TG in ('rain', 'snow', 'cold') else 0]
    tmp, dpt, wsp, p12, q12, psn, sn, nx = X8.T; nx = np.where(np.abs(nx) > 200, np.nan, nx); ok = ~np.isnan(p12 if TG in ('rain', 'snow') else tmp); raw = None
    if TG == 'rain': X = c_([lp(q12), p12])
    elif TG == 'snow': X = c_([lp(q12), p12, psn, lp(sn), p12 * np.nan_to_num(psn) / 100, tmp])
    elif TG == 'cold': lo = np.fmin(tmp, nx); mph = wsp * 1.15078; w_ = np.fmin(wind_chill(tmp, mph), wind_chill(lo, mph)); X = c_([w_, lo, mph]); raw = w_ <= 0
    elif TG == 'heat': hi = np.fmax(tmp, nx); h = heat_index(hi, dpt); X = c_([h, hi, dpt]); raw = h >= 100
    else: X = c_([dpt, tmp]); raw = dpt >= 70
    return ok, np.nan_to_num(X).astype(np.float32), raw
