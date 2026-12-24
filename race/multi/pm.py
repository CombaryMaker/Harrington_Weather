# The forecaster's ingredients (race/ingredients/ingr.py) and the multi-gradient groups (race/multi/multi.py) for the afternoon forecasts (thunderstorms):
# NOAA HRRR 12 UTC run, hours 7 and 11 (inside the afternoon 18-00 UTC), as issued, May-September 2020-2025. Same input run as the raced forecast.
# Usage: python3 pm.py      writes in_pm/ and mu_pm/ YYYYMMDD.npy.  Harrington Weather, Michael Hugh Harrington. Patent Pending.
import sys, os, time, datetime as dtm, numpy as np
sys.argv = sys.argv[:1] + ['0', '1']; sys.path[:0] = ['/home/claude/ingr', '/home/claude/multi']; import ingr as I; F1 = dict(I.F); import multi as M
from concurrent.futures import ThreadPoolExecutor
I.F = {**M.I.F, **F1}; I.B = I.B.replace('t18z', 't12z'); os.makedirs('in_pm', exist_ok=True); os.makedirs('mu_pm', exist_ok=True)
D = [d for d in (dtm.date(2020, 1, 1) + dtm.timedelta(k) for k in range(2192)) if 5 <= d.month <= 9][::-1]; ex = ThreadPoolExecutor(14); t0 = time.time(); n = 0
if os.environ.get('DAYS'): D = [dtm.date.fromisoformat(x) for x in os.environ['DAYS'].split(',')]
for d in D:
    f, g = f'in_pm/{d:%Y%m%d}.npy', f'mu_pm/{d:%Y%m%d}.npy'
    if os.path.exists(f) and os.path.exists(g): continue
    A = [I.hour(d, h, ex) for h in (7, 11)]
    if any(x is None for x in A): print(d, 'missing', flush=True); continue
    np.save(f, np.concatenate([I.table(x) for x in A], 1)); a, b = (M.table(x)[1] for x in A); np.save(g, np.concatenate([(a + b) / 2, b - a], 1)); n += 1
    if n % 50 == 1: print(d, n, 'of', len(D), round(time.time() - t0), 's', flush=True)
print('done', flush=True)
