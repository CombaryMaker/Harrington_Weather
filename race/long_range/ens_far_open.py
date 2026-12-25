# ECMWF's 50 members, evening 00-06 UTC, rain only, from ECMWF's own open data, October to April; output as ens_wb.py. Usage: python3 ens_far_open.py YEAR LEAD K N    Michael Hugh Harrington
import sys, os, time, datetime as dtm; Y, l, K, N = (int(x) for x in sys.argv[1:5]); import ens_open as O; from concurrent.futures import ThreadPoolExecutor
pool = ThreadPoolExecutor(24); J = [d for d in (dtm.date(Y, 1, 1) + dtm.timedelta(k) for k in range(365)) if d.month in (10, 11, 12, 1, 2, 3, 4)][K::N]; t0 = time.time(); q2 = ThreadPoolExecutor(2); h = 24 * (l - 1)
for n, d in enumerate(J):
    f = f'ens/{d:%Y%m%d}_{l}.npz'
    if os.path.exists(f): continue
    R = d - dtm.timedelta(l - 1); x0, x1 = q2.map(lambda s: O.field(R, s, 'tp', pool), (h + 12, h + 18))
    if x0 is None or x1 is None or len(x0['na']) != len(x1['na']): print('missing', d, flush=True); continue
    O.save(f, x1['na'] - x0['na'], None)
    if n % 20 == 0: print(d, n, 'of', len(J), round(time.time() - t0), 's', flush=True)
print('done')
