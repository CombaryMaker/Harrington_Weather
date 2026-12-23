# Harrington Weather - the smaller map cells: places for the frozen models between the stations. Run once. Patent Pending.
# Writes race/cells/: stations.csv (one row per small cell of data/pop_cells.json, same order; elevation from NOAA's HRRR terrain),
# hrrr_points.npz (nearest HRRR grid point) and near.npz (three nearest stations and weights, for the 2005-2014 climatology).
import json, os, sys, numpy as np, pandas as pd, h3, eccodes, requests
from scipy.spatial import cKDTree
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); O = os.path.join(R, 'race', 'cells'); os.makedirs(O, exist_ok=True)
rings = json.load(open(os.path.join(R, 'data', 'pop_cells.json')))
ids = [h3.latlng_to_cell(float(np.mean([p[1] for p in r])), float(np.mean([p[0] for p in r])), 4) for r in rings]; assert len(set(ids)) == len(ids)
la, lo = np.array([h3.cell_to_latlng(c) for c in ids]).T
u = 'https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.20261222/conus/hrrr.t18z.wrfsfcf06.grib2'; rows = [l.split(':') for l in requests.get(u + '.idx').text.strip().split('\n')]
def rng(nm): return next(k for k, r in enumerate(rows) if r[3] == nm and r[4] == 'surface')
i = rng('HGT'); b = requests.get(u, headers={'Range': f'bytes={rows[i][1]}-{int(rows[i + 1][1]) - 1}'}).content
g = eccodes.codes_new_from_message(b); ny, nx = eccodes.codes_get(g, 'Ny'), eccodes.codes_get(g, 'Nx'); z = eccodes.codes_get_values(g)
i = rng('LAND'); b = requests.get(u, headers={'Range': f'bytes={rows[i][1]}-{int(rows[i + 1][1]) - 1}'}).content; land = eccodes.codes_get_values(eccodes.codes_new_from_message(b))
gla, glo = eccodes.codes_get_array(g, 'latitudes'), eccodes.codes_get_array(g, 'longitudes')
def xyz(a, b): a, b = np.radians(a), np.radians(b); return np.column_stack([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)])
d, k = cKDTree(xyz(gla, glo)).query(xyz(la, lo)); print('farthest grid point', round(float(d.max()) * 6371, 1), 'km', 'elevation', z[k].min(), z[k].max())
pd.DataFrame({'sid': [f'c{i}' for i in range(len(ids))], 'lat': la.round(4), 'lon': lo.round(4), 'elev': z[k].round(1), 'land': (land[k] > 0.5).astype(int)}).to_csv(os.path.join(O, 'stations.csv'), index=False)
np.savez(os.path.join(O, 'hrrr_points.npz'), j=k // nx, i=k % nx, ny=ny, nx=nx)
S = pd.read_csv(os.path.join(R, 'race', 'days', 'stations.csv')); a, b_, a2, b2 = np.radians(la)[:, None], np.radians(lo)[:, None], np.radians(S.lat.values), np.radians(S.lon.values)
km = 6371 * 2 * np.arcsin(np.sqrt(np.sin((a - a2) / 2) ** 2 + np.cos(a) * np.cos(a2) * np.sin((b_ - b2) / 2) ** 2)); n = np.argsort(km, 1)[:, :3]; w = 1 / np.maximum(np.take_along_axis(km, n, 1), 10.0)
np.savez(os.path.join(O, 'near.npz'), n=n, w=w / w.sum(1, keepdims=True), km=np.take_along_axis(km, n, 1)[:, 0]); print('cells', len(ids), 'median distance to a station', round(float(np.median(km.min(1)) / 1.609)), 'miles, 95%', round(float(np.percentile(km.min(1), 95) / 1.609)))
# same grid point rule as the races: the stations' own points come out the same
_, ks = cKDTree(xyz(gla, glo)).query(xyz(S.lat.values, S.lon.values)); P = np.load(os.path.join(R, 'race', 'days', 'hrrr_points.npz')); print('station points as in the races:', bool((P['j'] == ks // nx).all() and (P['i'] == ks % nx).all()), '| terrain against station elevation, median difference', round(float(np.median(np.abs(z[ks] - S.elev))), 1))
