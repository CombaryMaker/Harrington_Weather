# Harrington Weather - NOAA's chance of rain (or other precipitation, 0.01 inch or more) for the app's map.
# Source: National Weather Service forecast (National Digital Forecast Database, 12-hour chance of precipitation), read from
# NOAA's public archive. This is NOAA's own forecast, only averaged over the map cells; no Harrington method is involved.
# Usage: python noaa_pop.py cells <data folder>     writes the fixed map cells once: pop_cells.json, and pipeline/pop_points.npz
#        python noaa_pop.py run <out folder>        writes noaa_pop.json: per 12-hour period the chance in every cell, -1 = none
import json, math, os, sys, datetime as dtm
import numpy as np, requests, eccodes
HERE = os.path.dirname(os.path.abspath(__file__)); ISO = '%Y-%m-%dT%H:%MZ'
URL = 'https://noaa-ndfd-pds.s3.amazonaws.com/opnl/AR.conus/VP.{}/ds.pop12.bin'
NX, NY, D, LA1, LO1 = 2145, 1377, 2539.703, 20.191999, 238.445999
def xy(lat, lon):                                     # the file's Lambert grid: sphere of 6371200 m, tangent at 25 N, 95 W
    n = math.sin(math.radians(25)); F = math.cos(math.radians(25)) * np.tan(math.pi / 4 + math.radians(25) / 2) ** n / n
    r = 6371200 * F / np.tan(math.pi / 4 + np.radians(lat) / 2) ** n; th = n * np.radians((np.asarray(lon) - 265 + 540) % 360 - 180)
    return r * np.sin(th), -r * np.cos(th)
def index(lat, lon):
    x0, y0 = xy(LA1, LO1); x, y = xy(np.asarray(lat), np.asarray(lon)); i = np.rint((x - x0) / D).astype(int); j = np.rint((y - y0) / D).astype(int)
    return np.where((i >= 0) & (i < NX) & (j >= 0) & (j < NY), j * NX + i, -1)
def fields():
    seen = set()
    for vp in ('001-003', '004-007'):
        r = requests.get(URL.format(vp), timeout=90); r.raise_for_status(); b = r.content; p = b.find(b'GRIB')
        while p >= 0:
            l = int.from_bytes(b[p + 8:p + 16], 'big'); g = eccodes.codes_new_from_message(b[p:p + l]); G = lambda k: eccodes.codes_get(g, k)
            assert (G('Nx'), G('Ny'), G('gridType'), G('jScansPositively'), G('iScansNegatively')) == (NX, NY, 'lambert', 1, 0)
            assert abs(G('latitudeOfFirstGridPointInDegrees') - LA1) < 1e-4 and abs(G('longitudeOfFirstGridPointInDegrees') - LO1) < 1e-4
            t = lambda d, h: dtm.datetime.strptime(f'{d}{h:04d}', '%Y%m%d%H%M')
            end = t(G('validityDate'), G('validityTime')); made = t(G('dataDate'), G('dataTime'))
            v = eccodes.codes_get_values(g).reshape(NY, NX)
            if G('alternativeRowScanning'): v = v.copy(); v[1::2] = v[1::2, ::-1]          # every second row is stored right to left
            v = np.where((v < 0) | (v > 100), np.nan, v); eccodes.codes_release(g)
            if end not in seen: seen.add(end); yield end, made, v
            p = b.find(b'GRIB', p + l)
def cells(data):
    import h3
    _, _, v = next(fields()); ok = ~np.isnan(v.ravel()); box = h3.LatLngPoly([(24, -126), (24, -66), (50, -66), (50, -126)])
    feats, idx = [], []
    for c in sorted(h3.polygon_to_cells(box, 4)):
        pts = np.array([h3.cell_to_latlng(k) for k in h3.cell_to_children(c, 6)]); ix = index(pts[:, 0], pts[:, 1]); good = (ix >= 0) & ok[np.maximum(ix, 0)]
        if good.sum() < 20: continue                                                        # under about 40% of the cell has a forecast
        idx.append(np.where(good, ix, -1)); feats.append([[round(lo, 3), round(la, 3)] for la, lo in h3.cell_to_boundary(c)])
    n = max(map(len, idx)); np.savez_compressed(os.path.join(HERE, 'pop_points.npz'), i=np.array([np.pad(a, (0, n - len(a)), constant_values=-1) for a in idx], np.int32))
    json.dump(feats, open(os.path.join(data, 'pop_cells.json'), 'w'), separators=(',', ':')); print('cells', len(feats))
def run(out):
    I = np.load(os.path.join(HERE, 'pop_points.npz'))['i']; now = dtm.datetime.now(dtm.timezone.utc).replace(tzinfo=None); P = []
    for end, made, v in fields():
        if end <= now or end > now + dtm.timedelta(hours=100): continue
        x = np.where(I >= 0, v.ravel()[np.maximum(I, 0)], np.nan); n = (~np.isnan(x)).sum(1)
        m = np.where(n > 0, np.nansum(x, 1) / np.maximum(n, 1), -1)
        P.append({'from': (end - dtm.timedelta(hours=12)).strftime(ISO), 'to': end.strftime(ISO), 'made': made.strftime(ISO), 'p': [int(round(q)) for q in m]})
    if not P: sys.exit('no periods')
    P.sort(key=lambda q: q['from']); os.makedirs(out, exist_ok=True)
    json.dump({'cells': len(I), 'periods': P}, open(os.path.join(out, 'noaa_pop.json'), 'w'), separators=(',', ':'))
    print('NOAA chance of rain:', len(P), 'periods from', P[0]['from'], 'to', P[-1]['to'], '| cells', len(I))
if __name__ == '__main__': (cells if sys.argv[1] == 'cells' else run)(sys.argv[2])
