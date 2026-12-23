# TWO AND THREE DAYS AHEAD: the yearly re-tuning and the final score tables.
# Michael Hugh Harrington (Sets, Cascades, Multi-Line, multi-size Complexity). Patent Pending. Measured values only.
# License: LICENSE.txt (free for weather-related use). The tutorial with every step in words: https://michaelharrington.com/climate.html
#
# Reads the forecasts that the race scripts saved (saved/*.npz) and prints, for each race and test period, one row per forecast:
#   ranking (AUC), accuracy (Brier skill against climatology), warning score (CSI), hit rate, false-alarm ratio, hits, false alarms, misses.
#   1. snow, three days ahead        2. heavy rain, three days ahead        3. heavy snow, two days ahead
# (Ordinary snow and heavy rain two days ahead need no yearly re-tuning: snow_day2.py and rain_day2.py print their tables.)
#
# YEARLY RE-TUNING: for test year Y the last regression and the yes/no cut-off are fitted on the two years before Y, never on Y itself,
# starting with 2021 (so 2022 is tuned on 2021 alone). NOAA's rescaled rows get the same yearly re-tuning.
# Usage: python3 tune_and_score.py
import numpy as np, pandas as pd, os
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
YEARS, FIRST = range(2022, 2026), 2021
def logit(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p))
def csi(hits, false_alarms, misses): return hits / np.maximum(hits + false_alarms + misses, 1)

def fit(X, y, V):
    """a logistic regression fitted on the rows V, applied to every row"""
    X = np.nan_to_num(X); mean, sd = X[V].mean(0), X[V].std(0) + 1e-6
    return LogisticRegression(C=0.5, max_iter=3000).fit((X[V] - mean) / sd, y[V]).predict_proba((X - mean) / sd)[:, 1]

def best_cutoff(p, y, V):
    """the cut-off with the highest warning score on the rows V"""
    p, y = p[V], y[V]; cand = np.unique(np.quantile(p, np.linspace(0.8, 0.9999, 400)))
    return cand[int(np.argmax([csi((yes & y).sum(), (yes & ~y).sum(), (~yes & y).sum()) for yes in (p >= c for c in cand)]))]

def retune(X, y, yr, usable):
    """yearly re-tuning: returns the forecast and its yes/no call for the test years"""
    p, yes = np.zeros(len(y)), np.zeros(len(y), bool)
    for Y in YEARS:
        V = usable & (yr < Y) & (yr >= max(Y - 2, FIRST)); f = fit(X, y, V); T = yr == Y
        p[T] = f[T]; yes[T] = f[T] >= best_cutoff(f, y, V)
    return p, yes

def as_issued(p): return p, p >= 0.5

def cross_check(P, clim):
    """the multi-size Complexity inputs: the four sizes, the gaps between neighbouring sizes, the climatology"""
    return np.column_stack([logit(P[q]) for q in range(4)] + [logit(P[q]) - logit(P[q + 1]) for q in range(3)] + [np.log(clim + 1e-4)])

def table(title, y, yr, clim, use, forecasts, date, out):
    for period, T in (('2022-2024', (yr >= 2022) & (yr <= 2024) & use), ('2025', (yr == 2025) & use)):
        t, cl = y[T], clim[T]; print(f'\n=== {title}, {period}: {T.sum():,} station-nights, {t.sum():,} events ===', flush=True)
        for name, (p, yes) in forecasts.items():
            p_, w = p[T], yes[T]; h, f, m = (w & t).sum(), (w & ~t).sum(), (~w & t).sum()
            r = dict(race=title, period=period, method=name, AUC=round(roc_auc_score(t, p_), 4), Brier_skill=round(1 - np.mean((p_ - t) ** 2) / np.mean((cl - t) ** 2), 4), CSI=round(csi(h, f, m), 4),
                     hit_rate=round(h / (h + m), 4), false_alarm_ratio=round(f / max(h + f, 1), 4), hits=int(h), false_alarms=int(f), misses=int(m)); out.append(r)
            print(f"  {name:36s} AUC {r['AUC']:.4f}  Brier skill {r['Brier_skill']:+.4f}  CSI {r['CSI']:.4f}  hit {r['hit_rate']:.4f}  far {r['false_alarm_ratio']:.4f}  {h:6,} {f:6,} {m:6,}", flush=True)

def load(name): z = np.load(f'saved/{name}.npz'); return {k: z[k] for k in z.files}

out = []; Z = {}
for race, title in (('snow', 'Snow, day 3'), ('rain', 'Heavy rain, day 3')):
    if not os.path.isfile(f'saved/{race}_day3.npz'): continue
    z = Z[race] = load(f'{race}_day3'); y, yr, ok, clim = z['y'].astype(bool), z['yr'], z['ok'], z['clim']; P = [z[f'p{q}'] for q in range(4)]
    X = cross_check(P, clim); M = np.column_stack([logit(z['p_mos']), z['mos_raw']]); R = lambda A, use=ok: retune(A, y, yr, use); one = lambda p: logit(p)[:, None]; ours = R(X)
    table(title + ', against GFS MOS and GFS', y, yr, clim, ok, {'NOAA GFS MOS 18Z, raw': as_issued(z['mos_raw']), 'NOAA GFS MOS 18Z, re-tuned': R(M), 'NOAA GFS 18Z, raw': as_issued(z['model_raw']), 'NOAA GFS 18Z, re-tuned': R(one(z['p_model'])),
          'Ours, grid point only': R(one(P[0])), 'Ours, multi-size Complexity': ours, 'NOAA MOS + ours': R(np.column_stack([M, X]))}, z['date'], out)
    nb = z['nb'] & ok                                                            # the rows that have a National Blend forecast
    table(title + ', against the National Blend', y, yr, clim, nb, {'NOAA National Blend 19Z, raw': as_issued(z['blend_raw']), 'NOAA National Blend 19Z, re-tuned': R(one(z['p_blend']), nb),
          'Ours, multi-size Complexity': ours, 'NOAA Blend + ours': R(np.column_stack([logit(z['p_blend']), X]), nb)}, z['date'], out)

if all(os.path.isfile(f'saved/{n}.npz') for n in ('heavysnow_day2', 'snow_day2', 'snow_day3')):
    h, s2, s3 = load('heavysnow_day2'), load('snow_day2'), Z['snow']; assert (h['date'] == s2['date']).all() and (h['si'] == s2['si']).all()
    y, yr, ok, clim = h['y'].astype(bool), h['yr'], h['ok'], h['clim']
    k2, k3 = h['date'].astype(np.int64) * 1000 + h['si'], s3['date'].astype(np.int64) * 1000 + s3['si']; o = np.argsort(k3); at = np.clip(np.searchsorted(k3[o], k2), 0, len(k3) - 1); found = k3[o][at] == k2
    print(f'\nheavy snow rows with a three-day snow forecast for the same evening: {100 * found.mean():.2f}%  (the others use the two-day one)')
    common = [logit(s2[f'p{q}']) for q in range(4)]                                                          # cascade 1: from ordinary snow, two days ahead
    longer = [logit(np.where(found, s3[f'p{q}'][o][at], s2[f'p{q}'])) for q in range(4)]                     # cascade 2: from ordinary snow, three days ahead
    X = np.column_stack([cross_check([h[f'p{q}'] for q in range(4)], clim)] + common + longer); M = np.column_stack([logit(h['p_mos']), h['mos_raw']]); R = lambda A: retune(A, y, yr, ok)
    table('Heavy snow, day 2', y, yr, clim, ok, {'NOAA GFS MOS 18Z, raw': as_issued(h['mos_raw']), 'NOAA GFS MOS 18Z, re-tuned': R(M), 'NOAA HRRR 18Z, raw': as_issued(h['model_raw']), 'NOAA HRRR 18Z, re-tuned': R(logit(h['p_model'])[:, None]),
          'Ours, multi-size + two cascades': R(X), 'NOAA MOS + ours': R(np.column_stack([M, X]))}, h['date'], out)
pd.DataFrame(out).to_csv('saved/final_scores.csv', index=False)
