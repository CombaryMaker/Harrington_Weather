# The forecaster's ingredients (race/ingredients/ingr.py) and the multi-gradient groups (race/multi/multi.py) for two days ahead:
# NOAA HRRR 18 UTC run of the day BEFORE the event day, hours 32 and 35 (inside the evening 00-06 UTC), as issued, 2020-2025; file date = event day.
# Usage: python3 d2.py K N      writes in_d2/ and mu_d2/ YYYYMMDD.npy.  Harrington Weather, Michael Hugh Harrington. Patent Pending.
import sys, os, time, datetime as dtm, numpy as np
K_, N_ = int(sys.argv[1]), int(sys.argv[2]); sys.argv = sys.argv[:1] + ['0', '1']; sys.path[:0] = ['/home/claude/ingr', '/home/claude/multi']; import ingr as I; F1 = dict(I.F); import multi as M
from concurrent.futures import ThreadPoolExecutor
I.F = {**M.I.F, **F1}; os.makedirs('in_d2', exist_ok=True); os.makedirs('mu_d2', exist_ok=True)
D = [d for d in (dtm.date(2020, 1, 1) + dtm.timedelta(k) for k in range(2192)) if True][::-1][K_::N_]; D.sort(key=lambda d: 4 < d.month < 10); ex = ThreadPoolExecutor(14); t0 = time.time(); n = 0
if os.environ.get('DAYS'): D = [dtm.date.fromisoformat(x) for x in os.environ['DAYS'].split(',')]
for d in D:
    f, g = f'in_d2/{d:%Y%m%d}.npy', f'mu_d2/{d:%Y%m%d}.npy'
    if os.path.exists(f) and os.path.exists(g): continue
    A = [I.hour(d - dtm.timedelta(days=1), h, ex) for h in (32, 35)]
    if any(x is None for x in A): print(d, 'missing', flush=True); continue
    np.save(f, np.concatenate([I.table(x) for x in A], 1)); a, b = (M.table(x)[1] for x in A); np.save(g, np.concatenate([(a + b) / 2, b - a], 1)); n += 1
    if n % 50 == 1: print(d, n, 'of', len(D), round(time.time() - t0), 's', flush=True)
print('done', flush=True)
