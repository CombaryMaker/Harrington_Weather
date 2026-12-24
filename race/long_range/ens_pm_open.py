# ECMWF's 50 members, afternoon 18-00 UTC, from ECMWF's own open data: same outputs as ens_pm.py. Usage: python3 ens_pm_open.py FIRST LAST LEADS OUT [K N] (afternoon dates D)   Michael Hugh Harrington. Measured values only.
import sys, os, time, datetime as dtm, numpy as np; A = sys.argv[1:]; import ens_open as O; from concurrent.futures import ThreadPoolExecutor
a, b = (dtm.date.fromisoformat(x) for x in A[:2]); LS = [int(x) for x in A[2].split(',')]; OUT = A[3]; K, N = (int(A[4]), int(A[5])) if len(A) > 5 else (0, 1); os.makedirs(OUT, exist_ok=True); pool = ThreadPoolExecutor(20); t0 = time.time(); n = 0
J = [(a + dtm.timedelta(k), l) for k in range((b - a).days + 1) for l in LS][K::N]
for d, l in J:
    f = f'{OUT}/{d:%Y%m%d}_{l}.npz'; n += 1
    if os.path.exists(f): continue
    R = d - dtm.timedelta(l - 1); h = 24 * (l - 1); q3 = ThreadPoolExecutor(3); x0, x1, T = q3.map(lambda z: O.field(R, z[0], z[1], pool), [(h + 6, 'tp'), (h + 12, 'tp'), (h + 12, '2t')])
    if x0 is None or x1 is None or T is None or len({len(x0['na']), len(x1['na']), len(T['na'])}) > 1: print('missing', d, l, flush=True); continue
    r = np.maximum((x1['na'] - x0['na']) * 1000.0, 0)[:, ::-1]; t = ((T['na'] - 273.15) * 1.8 + 32)[:, ::-1]; s = 50 / len(r); o = {}
    o['tn'] = np.round(np.stack([(t >= c).sum(0) for c in (75, 80, 85, 90, 95, 100)]) * s).astype(np.uint8); o['tm'], o['ts'] = t.mean(0).astype(np.float16), t.std(0).astype(np.float16)
    o['rn'] = np.round(np.stack([(r >= c).sum(0) for c in (.254, 1, 2.54, 5.08, 12.7, 25.4)]) * s).astype(np.uint8); o['rm'] = r.mean(0).astype(np.float16); np.savez_compressed(f + '.tmp.npz', **o); os.replace(f + '.tmp.npz', f)
    if n % 5 == 0: print(d, l, n, 'of', len(J), round(time.time() - t0), 's', flush=True)
print('done', round(time.time() - t0), 's', flush=True)
