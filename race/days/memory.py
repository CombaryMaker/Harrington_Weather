# PASS 2, step d: station memory for the temperature targets. Michael Hugh Harrington. Patent Pending. Measured values only.
import numpy as np, os, datetime as dtm, warnings; warnings.filterwarnings('ignore')
from wxcalc import heat_index, wind_chill
O0 = dtm.date(2015, 1, 1).toordinal(); OD = dtm.date(2025, 12, 31).toordinal() - O0 + 1; NS = 384
def KF(k): return (k - 273.15) * 1.8 + 32
def gfs(TG, lead):
    """the GFS values of the target, by date of the evening: (day, station, 4) = main value, temperature, dew point, wind (3 x 3 points mean)"""
    fn = f'mem_{"night" if TG == "cold" else "pm"}_{lead}.npy'
    if os.path.exists(fn): return np.load(fn)
    G = np.full((OD, NS, 4), np.nan, np.float32); B = lead - 1
    for k in range(OD):
        D = dtm.date.fromordinal(O0 + k)
        if (D.month in (10, 11, 12, 1, 2, 3, 4)) != (TG == 'cold'): continue
        f = f'd{lead}/temp/{D - dtm.timedelta(days=B):%Y%m%d}.npy'
        if not os.path.exists(f): continue
        H = np.load(f).reshape(NS, 3, 4, 4)[:, :, :, 1]; T, Td, W = KF(H[:, :, 0]), KF(H[:, :, 1]), np.hypot(H[:, :, 2], H[:, :, 3]) * 2.23694
        G[k] = np.column_stack([wind_chill(T, W).min(1), T.min(1), Td.min(1), W.max(1)] if TG == 'cold' else [heat_index(T, Td).max(1), T.max(1), Td.max(1), W.max(1)])
    np.save(fn, G); return G
def features(TG, lead, date, si):
    z = np.load('../wx5/truth.npz'); off = O0 - dtm.date(2005, 1, 1).toordinal(); g = lambda n: z[n][off:off + OD]
    obs = [g('wcmin'), g('tmin')] if TG == 'cold' else [g('himax'), g('tmax'), g('tdmax')]; G = gfs(TG, lead); F = []
    ref = [G[:, :, 0], G[:, :, 1]] if TG == 'cold' else [G[:, :, 0], G[:, :, 1], G[:, :, 2]]
    if TG == 'humid': obs, ref = [obs[2], obs[1]], [ref[2], ref[1]]
    for o, f in zip(obs, ref):
        e = o - f; ok = ~np.isnan(e); e0 = np.nan_to_num(e)
        for tau in (7.0, 30.0):
            num = np.zeros((OD, NS), np.float32); den = num.copy(); a = np.exp(-1 / tau); n = d = np.zeros(NS)
            for k in range(OD): n = n * a + e0[k]; d = d * a + ok[k]; num[k], den[k] = n, d
            j = date - (lead - 1) - 1                                                       # last day that is over before the run day (run day = date - lead + 1)
            b = np.where(j >= 0, num[np.maximum(j, 0), si] / (den[np.maximum(j, 0), si] + 1.0), 0); F += [b, f[date, si] + b]
        F.append(f[date, si])
    F += [G[date, si, 1], G[date, si, 2], G[date, si, 3]]
    if lead == 4: P = gfs(TG, 5); m = 2 if TG == 'humid' else 0; F += [P[date, si, m], (P[date, si, m] + G[date, si, m]) / 2, P[date, si, 1]]
    return np.column_stack(F).astype(np.float32)
