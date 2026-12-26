# ECMWF's 50-member ensemble (IFS ENS), 12 UTC run, for the evening 00-06 UTC, 1 to 5 days ahead, North America and Europe, 0.25 degree.
# Source: ECMWF data in the public WeatherBench 2 archive (2016-2024). Michael Hugh Harrington. Measured values only: counts over the members.
# Per grid point: members with rain at or above each amount, mean, 90th percentile, largest; Oct-Apr also members with 2.54 mm and 2-m temperature <= 1 C.
# Usage: python3 ens_wb.py YEAR         writes ens/YYYYMMDD_<lead>.npz by the date D of the evening
import sys, os, time, datetime as dtm, numpy as np, requests, numcodecs
from concurrent.futures import ThreadPoolExecutor
G = 'https://storage.googleapis.com/weatherbench2/datasets/ifs_ens/2016-2024-1440x721.zarr/'; S = requests.Session(); numcodecs.blosc.set_nthreads(1)
AMT = [0.254, 1.0, 2.54, 5.08, 10.0, 12.7, 20.0, 25.4]; BOX = {'na': (24.0, 50.0, -126.0, -66.0)}
def raw(p):
    for k in range(6):
        try:
            r = S.get(G + p, timeout=120, stream=True)
            if r.status_code == 404: return None
            r.raise_for_status(); return r.raw.read(decode_content=True)
        except Exception: time.sleep(3 * (k + 1))
    raise SystemExit('cannot read ' + p)
import json; M = json.loads(raw('.zmetadata'))['metadata']
def small(n): z = M[n + '/.zarray']; return np.frombuffer(numcodecs.get_codec(z['compressor']).decode(raw(n + '/0')), z['dtype'])
LAT, LON, TIME, STEP = small('latitude'), small('longitude'), small('time'), small('prediction_timedelta')
def cut(b): la0, la1, lo0, lo1 = BOX[b]; lo = (LON + 180) % 360 - 180; j = np.nonzero((LAT >= la0) & (LAT <= la1))[0]; i = np.nonzero((lo >= lo0) & (lo <= lo1))[0]; o = np.argsort(LAT[j]); j = j[o]; i = i[np.argsort(lo[i])]; return j, i, LAT[j], lo[i]
CUT = {b: cut(b) for b in BOX}
def chunk(v, t, s):
    b = raw(f'{v}/{t}.0.{s}.0.0')
    if b is None: return None
    a = np.frombuffer(numcodecs.blosc.decompress(b), np.float32).reshape(50, 721, 1440); return {k: a[:, j[0]:j[-1] + 1][:, ::(1 if LAT[0] < LAT[-1] else -1)][:, :, i] if j[0] < j[-1] else a[:, j[-1]:j[0] + 1][:, ::-1][:, :, i] for k, (j, i, _, _) in CUT.items()}
def work(a):
    d, l = a; f = f'ens/{d:%Y%m%d}_{l}.npz'
    if os.path.exists(f): return 0
    run = d - dtm.timedelta(l - 1); t = int(((dtm.datetime(run.year, run.month, run.day, 12) - dtm.datetime(2016, 1, 1)).total_seconds()) // 43200); s = 4 * (l - 1) + 3
    x = chunk('total_precipitation_6hr', t, s)
    if x is None:
        a1 = chunk('total_precipitation', t, s); a0 = chunk('total_precipitation', t, s - 1) if a1 is not None else None
        if a0 is None: open(f[:-4] + '.none', 'w').close(); return -1
        x = {k: a1[k] - a0[k] for k in a1}
    cold = d.month in (10, 11, 12, 1, 2, 3, 4); T = chunk('2m_temperature', t, s) if cold and not RAINONLY else None; o = {}
    for k, v in x.items():
        v = np.nan_to_num(v * 1000.0, nan=-1.0); o[k + '_n'] = np.stack([(v >= q).sum(0) for q in AMT]).astype(np.uint8); w = np.sort(np.maximum(v, 0), 0)
        o[k + '_m'] = np.stack([np.minimum(z * 100, 65000) for z in (w.mean(0), w[44], w[-1])]).astype(np.uint16); o[k + '_bad'] = np.uint16((v < 0).sum() > 0)
        if T is not None: o[k + '_s'] = ((v >= 2.54) & (T[k] <= 274.15)).sum(0).astype(np.uint8); o[k + '_t'] = (T[k].mean(0) * 100).astype(np.uint16)
    np.savez_compressed(f, **o); return 1
if __name__ == '__main__':
    Y = int(sys.argv[1]); RAINONLY = len(sys.argv) > 2; os.makedirs('ens', exist_ok=True); np.savez('ens_grid.npz', **{f'{b}_{n}': v for b, c in CUT.items() for n, v in zip(('lat', 'lon'), c[2:])}, amounts=AMT)
    if TIME[1] - TIME[0] != 12: raise SystemExit('time step')
    J = [(dtm.date(Y, 1, 1) + dtm.timedelta(k), l) for k in range((dtm.date(Y, 12, 31) - dtm.date(Y, 1, 1)).days + 1) for l in (5, 4, 3, 2, 1)][::-1]; t0 = time.time(); n = 0; bad = 0
    with ThreadPoolExecutor(3) as ex:
        for r in ex.map(work, J):
            n += 1; bad += r == -1
            if n % 100 == 0: print(Y, n, 'of', len(J), 'missing', bad, round(time.time() - t0), 's', flush=True)
    print('done', Y, flush=True)
