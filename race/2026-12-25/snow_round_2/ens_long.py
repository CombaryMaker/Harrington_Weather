# ECMWF's ensemble 6 to 15 days ahead, October to April, same outputs as ens_wb.py. Usage: python3 ens_long.py YEAR LEADS     e.g. 2024 7,10,15
import sys; Y, LS = int(sys.argv[1]), [int(x) for x in sys.argv[2].split(',')]; sys.argv = [sys.argv[0], sys.argv[1]]
import ens_wb as w, datetime as dtm, time
from concurrent.futures import ThreadPoolExecutor
w.RAINONLY = False; J = [(d, l) for l in LS for d in (dtm.date(Y, 1, 1) + dtm.timedelta(k) for k in range(366)) if d.year == Y and d.month in (10, 11, 12, 1, 2, 3, 4)]; t0 = time.time(); bad = 0
import os; J = [a for a in J if not os.path.exists(f'ens/{a[0]:%Y%m%d}_{a[1]}.none')]
with ThreadPoolExecutor(3) as ex:
    for n, r in enumerate(ex.map(w.work, J)):
        bad += r == -1
        if n % 100 == 99: print(Y, n + 1, 'of', len(J), 'missing', bad, round(time.time() - t0), 's', flush=True)
print('done', Y, LS, flush=True)
