# ECMWF's 50 members, wind chill at 06 UTC, 10 and 12 days ahead, October-April. Same archive and grid as ens_wb.py. Usage: python3 ens_cold.py YEAR LEADS  -> ensc/YYYYMMDD_L.npz
import sys, os, time; Y, LS = int(sys.argv[1]), [int(x) for x in sys.argv[2].split(',')]; sys.argv = [sys.argv[0], sys.argv[1]]
import ens_wb as w, datetime as dtm, numpy as np
from concurrent.futures import ThreadPoolExecutor
os.makedirs('ensc', exist_ok=True)
def work(a):
    d, l = a; f = f'ensc/{d:%Y%m%d}_{l}.npz'
    if os.path.exists(f) or os.path.exists(f[:-4] + '.none'): return 0
    run = d - dtm.timedelta(l - 1); t = int(((dtm.datetime(run.year, run.month, run.day, 12) - dtm.datetime(2016, 1, 1)).total_seconds()) // 43200); s = 4 * (l - 1) + 3
    a_ = w.chunk('2m_temperature', t, s)
    if a_ is None: open(f[:-4] + '.none', 'w').write('temperature'); return -1
    b_ = w.chunk('10m_wind_speed', t, s)
    if b_ is None:
        u_, v_ = w.chunk('10m_u_component_of_wind', t, s), w.chunk('10m_v_component_of_wind', t, s)
        if u_ is None or v_ is None: open(f[:-4] + '.none', 'w').write('wind'); return -1
        b_ = {'na': np.hypot(u_['na'], v_['na'])}
    X = [a_['na'].astype(np.float32), b_['na'].astype(np.float32)]
    T = (X[0] - 273.15) * 1.8 + 32; V = X[1] * 2.23694; p = np.maximum(V, 3.0) ** 0.16; wc = 35.74 + 0.6215 * T - 35.75 * p + 0.4275 * T * p; wc = np.where((T <= 50) & (V >= 3), wc, T)
    np.savez_compressed(f, n=np.stack([(wc <= q).sum(0) for q in (20, 10, 0, -10, -20)]).astype(np.uint8), m=wc.mean(0).astype(np.float16), s=wc.std(0).astype(np.float16), t=T.mean(0).astype(np.float16), v=V.mean(0).astype(np.float16)); return 1
import json; print([k for k in w.M if 'wind' in k and '.zarray' in k][:6]); J = [(d, l) for l in LS for d in (dtm.date(Y, 1, 1) + dtm.timedelta(k) for k in range(366)) if d.year == Y and d.month in (10, 11, 12, 1, 2, 3, 4)]; t0 = time.time(); bad = 0
with ThreadPoolExecutor(3) as ex:
    for n, r in enumerate(ex.map(work, J)):
        bad += r == -1
        if n % 50 == 49: print(Y, n + 1, 'of', len(J), 'missing', bad, round(time.time() - t0), 's', flush=True)
print('done', Y, LS, flush=True)
