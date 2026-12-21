# Harrington Weather - rebuilds the small grid file (feats12.npz) that the hail and wind race scripts read.
# Design: Michael Hugh Harrington. Patent Pending.
#
# In the races this file was a by-product of the first hail round (race history: hail_vs_spc.py), which also stored
# reanalysis features in it. The final hail and wind races (hail_rt_noyday.py, wind_rt.py) and the HRRR fetch read only
# these parts of it: the 2.5-degree grid (lat, lon), the hail-prone area mask (yy, xx), and for 2005-2014 the day/area
# rows with their month, year and hail truth (used for climatology). Those parts depend only on the SPC hail report
# database and are rebuilt here with the same rule as hail_vs_spc.py:
#   truth  = any SPC hail report of 1 inch or more in the 2.5-degree area on the convective day (12 UTC - 12 UTC)
#   mask   = areas with at least 15 hail days in 2005-2016
# The reanalysis is not downloaded. The check at the end stops the build if the mask is not the 142 areas of the races.
# Usage (in a folder holding 1955-2024_hail.csv): python make_feats12.py
import numpy as np, pandas as pd, datetime as dtm, sys
lat = np.arange(55.0, 19.9, -2.5).astype(np.float32); lon = np.arange(235.0, 300.1, 2.5).astype(np.float32)   # NCEP 2.5-degree grid, 20-55N, 125-60W
NY, NX = len(lat), len(lon); assert (NY, NX) == (15, 27)
days = []; d = dtm.date(2005, 1, 1)
while d <= dtm.date(2024, 12, 31): days.append(f'{d:%Y-%m-%d}'); d += dtm.timedelta(days=1)
days = np.array(days); D = len(days)
H = pd.read_csv('1955-2024_hail.csv'); H = H[(H.yr >= 2005) & (H.mag >= 1.0) & (H.slat > 0)]
dt = pd.to_datetime(H.date + ' ' + H.time)
cday = (dt - pd.Timedelta(hours=6)).dt.strftime('%Y-%m-%d')
iy = np.round((lat[0] - H.slat.values) / 2.5).astype(int); ix = np.round(((H.slon.values % 360) - lon[0]) / 2.5).astype(int)
dmap = {d: i for i, d in enumerate(days)}
Yh = np.zeros((D, NY, NX), bool); Ysig = np.zeros((D, NY, NX), bool)
for d, a, b, m in zip(cday, iy, ix, H.mag.values):
    if d in dmap and 0 <= a < NY and 0 <= b < NX:
        Yh[dmap[d], a, b] = True
        if m >= 2.0: Ysig[dmap[d], a, b] = True
yr = np.array([int(d[:4]) for d in days]); mon = np.array([int(d[5:7]) for d in days])
mask = Yh[yr <= 2016].sum(0) >= 15
dd, yy, xx = np.nonzero(np.broadcast_to(mask, (D, NY, NX)))
print('days', D, 'hail-prone areas', int(mask.sum()))
if int(mask.sum()) != 142: sys.exit('the mask is not the 142 areas used in the races; stopping')
np.savez_compressed('feats12.npz', y=Yh[dd, yy, xx], ys=Ysig[dd, yy, xx], dd=dd, yy=yy, xx=xx, days=days, lat=lat, lon=lon, mon=mon[dd], yr=yr[dd])
