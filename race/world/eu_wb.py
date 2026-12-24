# ECMWF's ensemble over Europe for the evening 18-24 UTC, 12 UTC run, 1 to 5 days ahead (steps 12, 36, 60, 84, 108 h). Same outputs as ens_wb.py. Usage: python3 eu_wb.py YEAR
import sys, os, time, datetime as dtm, numpy as np
sys.argv = [sys.argv[0], sys.argv[1]]; import ens_wb as w
from concurrent.futures import ThreadPoolExecutor
w.BOX = {'eu': (35.0, 71.5, -25.0, 42.0)}; w.CUT = {'eu': w.cut('eu')}; os.makedirs('ens_eu', exist_ok=True); np.savez('ens_eu_grid.npz', lat=w.CUT['eu'][2], lon=w.CUT['eu'][3])
def work(a):
    d, l = a; f = f'ens_eu/{d:%Y%m%d}_{l}.npz'
    if os.path.exists(f) or os.path.exists(f[:-4] + '.none'): return 0
    run = d - dtm.timedelta(l - 1); t = (run - dtm.date(2016, 1, 1)).days * 2 + 1; s = 4 * (l - 1) + 2; x = w.chunk('total_precipitation_6hr', t, s)
    if x is None:
        a1 = w.chunk('total_precipitation', t, s); a0 = w.chunk('total_precipitation', t, s - 1) if a1 is not None else None
        if a0 is None: open(f[:-4] + '.none', 'w').close(); return -1
        x = {k: a1[k] - a0[k] for k in a1}
    T = w.chunk('2m_temperature', t, s) if d.month in (10, 11, 12, 1, 2, 3, 4) else None; v = np.maximum(np.nan_to_num(x['eu'] * 1000.0), 0); z = np.sort(v, 0)
    o = {'na_n': np.stack([(v >= q).sum(0) for q in w.AMT]).astype(np.uint8), 'na_m': np.stack([np.minimum(q * 100, 65000) for q in (z.mean(0), z[44], z[-1])]).astype(np.uint16), 'members': np.uint8(50)}
    if T is not None: o['na_s'] = ((v >= 2.54) & (T['eu'] <= 274.15)).sum(0).astype(np.uint8); o['na_t'] = (T['eu'].mean(0) * 100).astype(np.uint16)
    np.savez_compressed(f, **o); return 1
if __name__ == '__main__':
    Y = int(sys.argv[1]); J = [(dtm.date(Y, 1, 1) + dtm.timedelta(k), l) for k in range((dtm.date(Y, 12, 31) - dtm.date(Y, 1, 1)).days + 1) for l in (5, 4, 3, 2, 1)]; t0 = time.time(); n = bad = 0
    with ThreadPoolExecutor(3) as ex:
        for r in ex.map(work, J):
            n += 1; bad += r == -1
            if n % 100 == 0: print(Y, n, 'of', len(J), 'missing', bad, round(time.time() - t0), 's', flush=True)
    print('done', Y, flush=True)
