# Hail, real-time version (15 Dec 2026): replaces the after-the-fact reanalysis with NOAA HRRR's own 11 UTC run, which is
# complete about 12:15 UTC, before SPC's 13 UTC outlook. Two snapshots from that run: forecast hour 1 (12 UTC state) and
# forecast hour 7 (18 UTC, the afternoon the storms grow in), so the change between them (the "flow") is available too.
# Elevation layers: temperature, dewpoint at 1000/925/850/700/500 mb and 2 m; wind at 1000/850/500 mb; heights.
# Other data types: surface and most-unstable CAPE, CIN, precipitable water, low/middle/high cloud, cloud-base (LCL) and
# storm-top (equilibrium level) heights, helicity 0-1 / 0-3 km, shear 0-1 / 0-6 km, sea-level pressure, boundary-layer depth.
# Derived per grid point, then kept per 2.5-degree area (mean and max) and per 0.5-degree square (mean), per hour.
# Usage: python3 hrrr_rt.py 2015 2016
import sys, os, datetime as dtm, numpy as np, requests, eccodes, time
from concurrent.futures import ThreadPoolExecutor
Y0, Y1 = int(sys.argv[1]), int(sys.argv[2])
B = 'https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{d}/conus/hrrr.t11z.wrfsfcf{h:02d}.grib2'
FIELDS = [('TMP', '500 mb'), ('TMP', '700 mb'), ('TMP', '850 mb'), ('TMP', '925 mb'), ('TMP', '1000 mb'),
          ('DPT', '500 mb'), ('DPT', '700 mb'), ('DPT', '850 mb'), ('DPT', '925 mb'), ('DPT', '1000 mb'),
          ('UGRD', '500 mb'), ('VGRD', '500 mb'), ('UGRD', '850 mb'), ('VGRD', '850 mb'), ('UGRD', '1000 mb'), ('VGRD', '1000 mb'),
          ('HGT', '500 mb'), ('HGT', '700 mb'), ('HGT', '850 mb'), ('HGT', '1000 mb'),
          ('CAPE', 'surface'), ('CIN', 'surface'), ('CAPE', '255-0 mb'), ('PWAT', 'entire atmosphere'),
          ('LCDC', 'low cloud'), ('MCDC', 'middle cloud'), ('HCDC', 'high cloud'), ('HGT', 'level of adiabatic'), ('HGT', 'equilibrium level'),
          ('HLCY', '1000-0 m'), ('HLCY', '3000-0 m'), ('VUCSH', '0-6000 m'), ('VVCSH', '0-6000 m'), ('VUCSH', '0-1000 m'), ('VVCSH', '0-1000 m'),
          ('PRMSL|MSLMA', 'mean sea level'), ('DPT', '2 m'), ('TMP', '2 m'), ('HPBL', 'surface')]
NAMES = ['T500', 'Td850', 'lapse75', 'fzl_agl', 'mucape', 'sbcape', 'sbcin', 'pwat', 'lcl', 'el', 'srh1', 'srh3', 'shear06', 'shear01',
         'lowcld', 'midcld', 'highcld', 'prmsl', 'td2m', 'hpbl', 'ship', 'dd700', 'veer85', 'td925', 'dd850', 'T700', 'T850', 'u500', 'v500', 'mr_max']
HOURS = [1, 7]
os.makedirs('hrrr_rt', exist_ok=True)
S = requests.Session(); S.mount('https://', requests.adapters.HTTPAdapter(pool_connections=24, pool_maxsize=24))
def get(url, hdr=None):
    for a in range(4):
        try:
            r = S.get(url, headers=hdr, timeout=90)
            if r.status_code == 404: return None
            r.raise_for_status(); return r.content
        except Exception: time.sleep(2 * (a + 1))
    return None
def ranges(url, want):
    idx = get(url + '.idx')
    if idx is None: return None
    rows = [l.split(':') for l in idx.decode().strip().split('\n')]; out = []
    for nm, lv in want:
        rg = None
        for i, r in enumerate(rows):
            if len(r) > 5 and r[3] in nm.split('|') and r[4].startswith(lv) and 'max' not in r[5] and 'ave' not in r[5] and 'acc' not in r[5]:
                rg = (int(r[1]), int(rows[i + 1][1]) - 1 if i + 1 < len(rows) else ''); break
        out.append(rg)
    return out
def decode(m):
    g = eccodes.codes_new_from_message(m); v = eccodes.codes_get_values(g); eccodes.codes_release(g); return v
# grid, surface height (fixed), area/square groups
if not os.path.exists('hrrr_rt_static.npz'):
    u = B.format(d='20190520', h=1); rg = ranges(u, [('HGT', 'surface')])[0]
    g = eccodes.codes_new_from_message(get(u, {'Range': f'bytes={rg[0]}-{rg[1]}'}))
    np.savez('hrrr_rt_static.npz', la=eccodes.codes_get_array(g, 'latitudes').astype(np.float32), lo=eccodes.codes_get_array(g, 'longitudes').astype(np.float32),
             zs=eccodes.codes_get_values(g).astype(np.float32)); eccodes.codes_release(g)
ST = np.load('hrrr_rt_static.npz'); la, lo, zs = ST['la'], ST['lo'] % 360, ST['zs'].astype(np.float64)
def groups(step, ny, nx):
    iy = np.round((55.0 - la) / step).astype(int); ix = np.round((lo - 235.0) / step).astype(int)
    ok = (iy >= 0) & (iy < ny) & (ix >= 0) & (ix < nx); cell = np.where(ok, iy * nx + ix, -1)
    order = np.argsort(cell, kind='stable'); order = order[cell[order] >= 0]; cs = cell[order]
    starts = np.r_[0, np.nonzero(np.diff(cs))[0] + 1]; return order, starts, cs[starts], np.diff(np.r_[starts, len(cs)]), ny * nx
# only grid points inside the hail-prone 2.5-degree areas (the 142-area mask from the learning years) are processed
import scipy.sparse as sp
Fm = np.load('feats12.npz'); Mk = np.zeros((15, 27), bool); Mk[Fm['yy'], Fm['xx']] = True; del Fm
_iy = np.round((55.0 - la) / 2.5).astype(int); _ix = np.round((lo - 235.0) / 2.5).astype(int)
SEL = np.nonzero((_iy >= 0) & (_iy < 15) & (_ix >= 0) & (_ix < 27) & Mk[np.clip(_iy, 0, 14), np.clip(_ix, 0, 26)])[0]
la, lo, zs = la[SEL], lo[SEL], zs[SEL]
GC, GF = groups(2.5, 15, 27), groups(0.5, 71, 131)
def mean_matrix(G):
    order, starts, uc, cnt, n = G; cell = np.repeat(uc, cnt)
    return sp.csr_matrix((np.repeat(1.0 / cnt, cnt), (cell, order)), shape=(n, la.size))
MC, MF = mean_matrix(GC), mean_matrix(GF)
def mixr(td_k, p):   # g/kg from dewpoint (K) and pressure (hPa)
    e = 6.112 * np.exp(17.67 * (td_k - 273.15) / (td_k - 29.65)); return 622.0 * e / np.maximum(p - e, 1.0)
def derive(v):
    T5, T7, T8, T9, T10, D5, D7, D8, D9, D10, U5, V5, U8, V8, U10, V10, Z5, Z7, Z8, Z10, sbc, sbn, muc, pw, lc, mc, hc, lcl, el, s1, s3, u6, v6, u1, v1, msl, td2, t2, pbl = v
    lapse = (T7 - T5) / np.maximum((Z5 - Z7) / 1000.0, 0.1)
    # freezing level above ground: interpolate between levels with heights (1000, 850, 700, 500)
    fz = np.full(T5.shape, np.nan)
    for (ta, za), (tb, zb) in (((T10, Z10), (T8, Z8)), ((T8, Z8), (T7, Z7)), ((T7, Z7), (T5, Z5))):
        a, b = ta - 273.15, tb - 273.15; hit = (a >= 0) & (b < 0) & np.isnan(fz); w = a / np.where(a - b == 0, 1, a - b)
        fz = np.where(hit, za + w * (zb - za), fz)
    fz = np.where(np.isnan(fz), np.where(T10 < 273.15, 0.0, Z5), fz); fz_agl = np.maximum(fz - zs, 0)
    sh6 = np.hypot(u6, v6); sh1 = np.hypot(u1, v1)
    mr = np.maximum.reduce([mixr(td2, 1000.0), mixr(D9, 925.0), mixr(D8, 850.0)])
    t500 = T5 - 273.15
    ship = muc * np.clip(mr, 11, 13.6) * lapse * (-np.minimum(t500, -5.5)) * np.clip(sh6, 7, 27) / 42e6
    ship = np.where(muc < 1300, ship * muc / 1300, ship); ship = np.where(lapse < 5.8, ship * lapse / 5.8, ship); ship = np.where(fz_agl < 2400, ship * fz_agl / 2400, ship)
    d85 = np.degrees(np.arctan2(U8, V8)); d5 = np.degrees(np.arctan2(U5, V5)); veer = (d5 - d85 + 180) % 360 - 180
    return [t500, D8 - 273.15, lapse, fz_agl, muc, sbc, sbn, pw, lcl, el, s1, s3, sh6, sh1, lc, mc, hc, msl / 100.0, td2 - 273.15, pbl,
            np.maximum(ship, 0), T7 - D7, veer, D9 - 273.15, T8 - D8, T7 - 273.15, T8 - 273.15, U5, V5, mr]
def agg(f, G):
    order, starts, uc, cnt, n = G; fs = f[order]; m = np.full(n, np.nan, np.float32); x = m.copy()
    m[uc] = np.add.reduceat(fs, starts) / cnt; x[uc] = np.maximum.reduceat(fs, starts); return m, x
def fetch(d, h):
    url = B.format(d=d, h=h); rg = ranges(url, FIELDS)
    if rg is None or any(r is None for r in rg): return h, None
    return h, [get(url, {'Range': f'bytes={a}-{b}'}) for a, b in rg]
d = dtm.date(Y0, 1, 1); days = []
while d <= dtm.date(Y1, 12, 31): days.append(d); d += dtm.timedelta(days=1)
pool = ThreadPoolExecutor(1); inner = ThreadPoolExecutor(20); t0 = time.time()
def fetch_par(d, h):
    url = B.format(d=d, h=h); rg = ranges(url, FIELDS)
    if rg is None or any(r is None for r in rg): return h, None
    return h, list(inner.map(lambda r: get(url, {'Range': f'bytes={r[0]}-{r[1]}'}), rg))
for k, day in enumerate(days):
    fn = f'hrrr_rt/{day:%Y%m%d}.npz'
    if os.path.exists(fn): continue
    NV = len(NAMES); cm = np.full((2, NV, GC[4]), np.nan, np.float32); cx = cm.copy(); fm = np.full((2, NV, GF[4]), np.nan, np.float16); ok = 0
    for h, msgs in pool.map(lambda h: fetch_par(f'{day:%Y%m%d}', h), HOURS):
        if msgs is None or any(m is None for m in msgs): continue
        try:
            v = []
            for m in msgs:
                x = decode(m)
                if x.size != ST['la'].size: raise ValueError('size')
                v.append(x[SEL].astype(np.float32)); del x
        except Exception: continue
        del msgs
        hi = HOURS.index(h); ok += 1
        Dv = np.nan_to_num(np.array(derive([x.astype(np.float64) for x in v]), dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0); del v     # fields x points
        cm[hi] = (MC @ Dv.T).T; fm[hi] = (MF @ Dv.T).T.astype(np.float16)
        o, st_, uc, cnt, n = GC; cx[hi][:, uc] = np.maximum.reduceat(Dv[:, o], st_, axis=1)
        cm[hi][:, np.setdiff1d(np.arange(n), uc)] = np.nan; fm[hi][:, np.setdiff1d(np.arange(GF[4]), GF[2])] = np.nan
    np.savez(fn, cm=cm, cx=cx, fm=fm)
    if k % 30 == 0: print(day, 'hours ok', ok, round(time.time() - t0), 's', flush=True)
print('done', Y0, Y1, round(time.time() - t0), 's')
