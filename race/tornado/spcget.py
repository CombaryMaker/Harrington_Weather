# SPC outlook shapes: Day 1 issued 06 UTC (file 1200), 13 UTC, 16:30 UTC; Day 2 of the day before (06 and 17:30 UTC issues). -> spc/
import requests, os, time, datetime as dtm; from concurrent.futures import ThreadPoolExecutor
S = requests.Session(); os.makedirs('spc', exist_ok=True); U = 'https://www.spc.noaa.gov/products/outlook/archive/'
J = []; d = dtm.date(2018, 7, 1)
while d <= dtm.date(2026, 11, 30):
    p = d - dtm.timedelta(1); J += [(f'{U}{d.year}/day1otlk_{d:%Y%m%d}_{t}-shp.zip', f'spc/{d:%Y%m%d}_d1_{t}.zip') for t in ('1200', '1300', '1630')] + [(f'{U}{p.year}/day2otlk_{p:%Y%m%d}_1730-shp.zip', f'spc/{d:%Y%m%d}_d2_1730.zip')]; d += dtm.timedelta(1)
def one(a):
    if os.path.exists(a[1]): return 0
    for k in range(5):
        try:
            r = S.get(a[0], timeout=60)
            if r.status_code == 404: return 1
            r.raise_for_status(); open(a[1], 'wb').write(r.content); return 0
        except Exception: time.sleep(3 * (k + 1))
    return 1
t0 = time.time(); bad = 0
with ThreadPoolExecutor(8) as ex:
    for i, b in enumerate(ex.map(one, J)):
        bad += b
        if i % 1000 == 0: print(i, 'of', len(J), 'missing', bad, round(time.time() - t0), 's', flush=True)
print('done', bad)
