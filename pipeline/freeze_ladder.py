# Harrington Weather - fits the last step of the ladder forecasts on the two latest complete years and saves it. Run once, by hand, in the
# folder of the races (saved/*.npz of race_long.py, and those of days 2 and 3). Patent Pending.
# Usage: python freeze_ladder.py <folder with rain_day2.npz ...> <saved folder of days 4 and 5> <out.joblib>
import sys, numpy as np, joblib, datetime as dtm, pandas as pd, os
from sklearn.linear_model import LogisticRegression
from ladder_live import signal, cross, ROOT
A, B, out = sys.argv[1:4]; O0 = dtm.date(2015, 1, 1).toordinal(); OD = 4030; ST = pd.read_csv(os.path.join(ROOT, 'race', 'days', 'stations.csv')); NS = len(ST); la, lo = np.radians(ST.lat.values), np.radians(ST.lon.values)
d = 3959 * 2 * np.arcsin(np.sqrt(np.clip(np.sin((la[:, None] - la) / 2) ** 2 + np.cos(la[:, None]) * np.cos(la) * np.sin((lo[:, None] - lo) / 2) ** 2, 0, 1))); W = ((d > 0) & (d <= 130)).astype(np.float32)
def load(c, k): z = np.load(f'{A}/{c}_day{k}.npz' if k < 4 else f'{B}/{c}_d{k}.npz'); return {a: z[a] for a in z.files}
def grid(z): G = np.full((OD, NS), np.nan, np.float32); G[z['date'] - O0, z['si']] = signal([z[f'p{q}'] for q in range(4)]); return G
last, check = {}, {}
for c in ('rain', 'snow'):
    Z = {k: load(c, k) for k in range(2, 7)}; G = {k: grid(Z[k]) for k in Z}
    for k in range(2, 6):
        z = Z[k]; t, si = z['date'] - O0, z['si']; P = [z[f'p{q}'] for q in range(4)]; s = signal(P); X = [cross(P, z['clim'])]; f = lambda v: np.where(np.isnan(v), s, v)
        if k < 6:
            g = G[k + 1]; ok = ~np.isnan(g); nm = np.where(ok @ W.T > 0, np.nan_to_num(g) @ W.T / np.maximum(ok.astype(np.float32) @ W.T, 1), np.nan); X += [f(g[t, si]), f(nm[t, si])]
            if k < 5: X.append(f(G[k + 2][t, si]))
        X = np.column_stack(X); V = (z['yr'] >= 2024) & (z['ok'].astype(bool) if 'ok' in z else True); y = z['y'].astype(bool)
        mu, sd = X[V].mean(0), X[V].std(0) + 1e-6; lr = LogisticRegression(C=0.5, max_iter=3000).fit((X[V] - mu) / sd, y[V]); last[f'{c}{k}'] = (mu, sd, lr)
        w = z['yr'] == 2025; check[f'{c}{k}'] = dict(date=z['date'][w], si=si[w], p=lr.predict_proba((X[w] - mu) / sd)[:, 1]); print(c, k, 'rows', int(V.sum()), 'weights', lr.coef_[0].round(2))
joblib.dump({'last': last}, out, compress=3); joblib.dump(check, out + '.check'); print('saved', out)
