# Hail race vs NOAA SPC - extra source: NOAA HRRR 3 km model (public, AWS noaa-hrrr-bdp-pds).
# HRRR assimilates radar, surface stations, weather balloons, aircraft and satellite every hour.
# Fair timing: the 11 UTC run is complete about 12:15 UTC, before SPC's 13 UTC outlook. Forecast hours 2-18 = 13 UTC to 05 UTC.
# Fields (present in every year since 2014): hourly max updraft helicity 2-5 km (storm rotation) and hourly max total
# column graupel (soft hail / ice in the storm). Only the needed bytes are downloaded (byte ranges from the .idx files).
# FINE version for the multi-size Complexity cascade: 0.5-degree squares (about 35 miles). Per square and day: max of the hourly
# max, sum of the hourly means, and hours over two strength levels, for each field. Usage: python3 hrrr_fine.py 2015 2019
import sys, os, datetime as dtm, numpy as np, requests, eccodes, time
from concurrent.futures import ThreadPoolExecutor
Y0, Y1 = int(sys.argv[1]), int(sys.argv[2])
B = 'https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{d}/conus/hrrr.t11z.wrfsfcf{h:02d}.grib2'
FIELDS = [('MXUPHL', '5000-2000'), ('TCOLG', 'entire')]
HOURS = list(range(2, 19))
os.makedirs('hrrr_fine', exist_ok=True)
FY, FX = 71, 131                      # 0.5-degree squares, centres 55N..20N and 235E..300E
THR = [(25.0, 75.0), (20.0, 40.0)]     # updraft helicity m2/s2; graupel kg/m2
if not os.path.exists('hrrr_test/hrrr_latlon.npz'):           # HRRR grid point locations, read once from any field
    os.makedirs('hrrr_test', exist_ok=True); u = B.format(d='20190520', h=12)
    rows = [l.split(':') for l in requests.get(u + '.idx').text.strip().split('\n')]
    a_, b_ = int(rows[0][1]), int(rows[1][1]) - 1
    g = eccodes.codes_new_from_message(requests.get(u, headers={'Range': f'bytes={a_}-{b_}'}).content)
    np.savez('hrrr_test/hrrr_latlon.npz', la=eccodes.codes_get_array(g, 'latitudes').astype(np.float32),
             lo=eccodes.codes_get_array(g, 'longitudes').astype(np.float32)); eccodes.codes_release(g)
LL = np.load('hrrr_test/hrrr_latlon.npz'); la, lo = LL['la'], LL['lo'] % 360
iy = np.round((55.0 - la) / 0.5).astype(int); ix = np.round((lo - 235.0) / 0.5).astype(int)
ok = (iy >= 0) & (iy < FY) & (ix >= 0) & (ix < FX); cell = np.where(ok, iy * FX + ix, -1)
order = np.argsort(cell, kind='stable'); order = order[cell[order] >= 0]; cs = cell[order]
starts = np.r_[0, np.nonzero(np.diff(cs))[0] + 1]; ucell = cs[starts]; cnt = np.diff(np.r_[starts, len(cs)])
S = requests.Session(); S.mount('https://', requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16))
def get(url, hdr=None):
    for a in range(4):
        try:
            r = S.get(url, headers=hdr, timeout=60)
            if r.status_code == 404: return None
            r.raise_for_status(); return r.content
        except Exception: time.sleep(2 * (a + 1))
    return None
def fetch_hour(d, h):
    url = B.format(d=d, h=h); idx = get(url + '.idx')
    if idx is None: return h, None
    rows = [l.split(':') for l in idx.decode().strip().split('\n')]; out = []
    for nm, lv in FIELDS:
        rg = None
        for i, r in enumerate(rows):
            if len(r) > 5 and r[3] == nm and r[4].startswith(lv) and 'max' in r[5]:
                rg = (int(r[1]), int(rows[i + 1][1]) - 1 if i + 1 < len(rows) else ''); break
        out.append(get(url, {'Range': f'bytes={rg[0]}-{rg[1]}'}) if rg else None)
    return h, out
d = dtm.date(Y0, 1, 1); days = []
while d <= dtm.date(Y1, 12, 31): days.append(d); d += dtm.timedelta(days=1)
pool = ThreadPoolExecutor(16); t0 = time.time()
for k, day in enumerate(days):
    fn = f'hrrr_fine/{day:%Y%m%d}.npy'
    if os.path.exists(fn): continue
    hmax = np.full((len(FIELDS), len(HOURS), FY * FX), np.nan, np.float32); hmean = hmax.copy()
    for h, msgs in pool.map(lambda h: fetch_hour(f'{day:%Y%m%d}', h), HOURS):
        if msgs is None: continue
        for f, m in enumerate(msgs):
            if m is None: continue
            try:
                g = eccodes.codes_new_from_message(m); v = eccodes.codes_get_values(g); eccodes.codes_release(g)
            except Exception: continue
            if v.size != la.size: continue
            vs = v[order]
            hmax[f, h - 2, ucell] = np.maximum.reduceat(vs, starts); hmean[f, h - 2, ucell] = np.add.reduceat(vs, starts) / cnt
    res = np.full((len(FIELDS), 4, FY * FX), np.nan, np.float32)
    nh = np.sum(~np.isnan(hmax[0, :, ucell[0]]))
    if nh > 0:
        with np.errstate(all='ignore'):
            for f in range(len(FIELDS)):
                res[f, 0] = np.nanmax(hmax[f], 0); res[f, 1] = np.nansum(hmean[f], 0)
                res[f, 2] = np.sum(hmax[f] >= THR[f][0], 0); res[f, 3] = np.sum(hmax[f] >= THR[f][1], 0)
        res[:, :, np.setdiff1d(np.arange(FY * FX), ucell)] = np.nan
    np.save(fn, res)
    if k % 30 == 0: print(day, 'hours ok', int(nh), round(time.time() - t0), 's', flush=True)
print('done', Y0, Y1, round(time.time() - t0), 's')
