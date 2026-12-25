# ECMWF's 50 members for the afternoon 18-00 UTC (rain of the six hours, temperature at 00 UTC) and, May-September, the evening 00-06 UTC. Usage: python3 ens_pm.py YEAR LEADS -> enspm/
import sys, os, time; Y, LS = int(sys.argv[1]), [int(x) for x in sys.argv[2].split(',')]; sys.argv = [sys.argv[0], sys.argv[1]]
import ens_wb as w, datetime as dtm, numpy as np; from concurrent.futures import ThreadPoolExecutor
os.makedirs('enspm', exist_ok=True)
def work(a):
    d, l = a; f = f'enspm/{d:%Y%m%d}_{l}.npz'
    if os.path.exists(f): return 0
    run = d - dtm.timedelta(l - 1); t = int(((dtm.datetime(run.year, run.month, run.day, 12) - dtm.datetime(2016, 1, 1)).total_seconds()) // 43200); s = 4 * (l - 1) + 2; o = {}
    for k, v, q in (('r', 'total_precipitation_6hr', s), ('t', '2m_temperature', s), ('q', 'specific_humidity', None), ('e', 'total_precipitation_6hr', s + 1)):
        if q is None or k == 'e': continue
        x = w.chunk(v, t, q)
        if x is None: continue
        x = x['na'].astype(np.float32)
        if k == 't': x = (x - 273.15) * 1.8 + 32; o['tn'] = np.stack([(x >= c).sum(0) for c in (75, 80, 85, 90, 95, 100)]).astype(np.uint8); o['tm'], o['ts'] = x.mean(0).astype(np.float16), x.std(0).astype(np.float16)
        else: x = np.nan_to_num(x * 1000); o[k + 'n'] = np.stack([(x >= c).sum(0) for c in (.254, 1, 2.54, 5.08, 12.7, 25.4)]).astype(np.uint8); o[k + 'm'] = x.mean(0).astype(np.float16)
    np.savez_compressed(f, **o); return 1 if o else -1
J = [(d, l) for l in LS for d in (dtm.date(Y, 1, 1) + dtm.timedelta(k) for k in range(366)) if d.year == Y and d.month in (5, 6, 7, 8, 9)]; t0 = time.time(); bad = 0
with ThreadPoolExecutor(4) as ex:
    for n, r in enumerate(ex.map(work, J)):
        bad += r == -1
        if n % 50 == 49: print(Y, n + 1, 'of', len(J), 'missing', bad, round(time.time() - t0), 's', flush=True)
print('done', Y, LS, flush=True)
