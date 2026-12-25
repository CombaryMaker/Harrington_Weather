# Scores every file in this folder. Needs Python with numpy and pandas:  python score.py
# Accuracy: share of the long-term average's squared error removed (Brier skill). Ranking: chance that an event got a higher number than a non-event (area under the curve).
# Warnings: hits / (hits + misses + false alarms). Each opponent is compared only on rows where both forecasts exist.
import glob, numpy as np, pandas as pd
def ranking(p, y): r = pd.Series(p).rank().values; n = y.sum(); return (r[y == 1].sum() - n * (n + 1) / 2) / (n * (len(y) - n))
def warn(a, y): h = ((a == 1) & (y == 1)).sum(); return h / max(((a == 1) | (y == 1)).sum(), 1)
for f in sorted(glob.glob('*.csv.gz')):
    d = pd.read_csv(f); yr = d.date.str[:4].astype(int); y = d.happened.values; acc = lambda p, w: 1 - np.mean((p[w] - y[w]) ** 2) / np.mean((d.long_term_average.values[w] - y[w]) ** 2)
    for per, W in (('2022-2024', yr <= 2024), ('2025', yr == 2025)):
        for op in ('noaa_blend_retuned', 'ecmwf_retuned'):
            if op not in d or not W.any(): continue
            q, o = d[op].values, d.ours.values; w = (W & d[op].notna() & d.ours.notna()).values
            if op[0] == 'e' and 'ecmwf_temperature_available' in d: w = w & (d.ecmwf_temperature_available.values == 1)
            s = f'{f[:-7]:26s} {per:9s} {op:19s} days {d.date[w].nunique():5d} events {y[w].sum():6d} | accuracy ours {acc(o, w):.4f} theirs {acc(q, w):.4f} | ranking ours {ranking(o[w], y[w]):.4f} theirs {ranking(q[w], y[w]):.4f}'
            if op[0] == 'n': s += f' | warnings ours {warn(d.ours_yes.values[w], y[w]):.4f} theirs {warn(d.noaa_blend_yes.values[w], y[w]):.4f}'
            print(s)
