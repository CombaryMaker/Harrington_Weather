import numpy as np, datetime as dtm, re, requests, json; from concurrent.futures import ThreadPoolExecutor
B = np.load('base.npz'); N = B['nado'][:, 1, 0]; D = [dtm.date.fromordinal(int(x)) for x, v in zip(B['days'], N) if not np.isnan(v)]; D = [d for d in D if d.year >= 2023]; S = requests.Session()
def f(d):
    for k in range(4):
        try: h = S.get(f'http://data.nadocast.com/{d:%Y%m}/{d:%Y%m%d}/t0z/', timeout=40).text; break
        except Exception: h = ''
    m = re.search(r'conus_tornado_abs_calib_\d+_t00z_f12-35\.grib2".*?(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)', h, re.S); return str(d), m[1] if m else None
R = dict(ThreadPoolExecutor(5).map(f, D)); json.dump(R, open('nado_times.json', 'w')); import collections; c = collections.Counter(); n = collections.Counter()
for d, t in R.items(): n[d[:4]] += 1; c[d[:4]] += (t is None) or dtm.datetime.fromisoformat(t) >= dtm.datetime.fromisoformat(d + ' 13:00:00')
print('late or unknown by year', dict(c), 'of', dict(n))
