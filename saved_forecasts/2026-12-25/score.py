# Scores the saved forecasts in this folder.  Needs numpy and pandas.  Run:  python score.py
# Accuracy = share of the long-term average's squared error that the forecast removes (Brier skill score). Higher is better.
import glob, pandas as pd
def acc(d, c): return 1 - ((d[c]-d.happened)**2).sum() / ((d.long_term_average-d.happened)**2).sum()
print(f'{"file":34s} {"years":10s} {"rows":>7s} {"events":>6s} {"ours":>7s} {"opponent":>8s}')
for f in sorted(glob.glob('*.csv.gz')):
    d = pd.read_csv(f); d['year'] = d.date.str[:4].astype(int)
    ours, opp = ('ours', 'ecmwf_retuned') if 'ours' in d else ('ours_now', 'opponent')
    d = d.dropna(subset=[ours, opp])
    last = 2024
    first = 2019 if 'ours' in d else 2022
    if 'touch_up' in f: first = max(first, d.year.min())
    for name, m in ((f'{first}-{last}', (d.year >= first) & (d.year <= last)), ('2025', d.year == 2025)):
        s = d[m]
        if len(s): print(f'{f[:-7]:34s} {name:10s} {len(s):7d} {int(s.happened.sum()):6d} {acc(s,ours):7.4f} {acc(s,opp):8.4f}')
