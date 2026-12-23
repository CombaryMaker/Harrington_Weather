# Europe: rain of 18-24 UTC (6-hour total of the 00 UTC report) and snow reported in those hours, 2005-2025, stations of eu_all.csv with 300+ evenings in 2024
# and at least 25 miles apart (the most complete one is kept). Measured values only.
import io, sys, re, numpy as np, pandas as pd, requests, datetime as dtm
from concurrent.futures import ThreadPoolExecutor
D = pd.read_csv('eu_all.csv'); D = D[D.n00 >= 300].sort_values(['n00', 'sid'], ascending=[False, True]).reset_index(drop=True); keep = []
for i, r in D.iterrows():
    if all(3959 * 2 * np.arcsin(np.sqrt(np.sin(np.radians(r.lat - D.lat[j]) / 2) ** 2 + np.cos(np.radians(r.lat)) * np.cos(np.radians(D.lat[j])) * np.sin(np.radians(r.lon - D.lon[j]) / 2) ** 2)) >= 25 for j in keep): keep.append(i)
ST = D.loc[keep].sort_values('sid').reset_index(drop=True); ST[['sid', 'name', 'lat', 'lon', 'elev']].to_csv('eu_stations.csv', index=False); print('stations', len(ST), flush=True)
T0 = pd.Timestamp('2005-01-01'); ND = (pd.Timestamp('2025-12-31') - T0).days + 1; RS = np.full((ND, len(ST)), np.nan, np.float32); SN = np.zeros((ND, len(ST)), bool)
S = requests.Session(); S.mount('https://', requests.adapters.HTTPAdapter(pool_connections=12, pool_maxsize=12)); SNOW = re.compile(r'(?<!BL)(?<!DR)SN')
def one(a):
    i, y = a; u = f'https://noaa-ghcnh-pds.s3.amazonaws.com/hourly/access/by-year/{y}/parquet/GHCNh_{ST.sid[i]}_{y}.parquet'
    for k in range(4):
        try:
            r = S.get(u, timeout=60)
            if r.status_code == 404: return
            r.raise_for_status(); import pyarrow.parquet as pq; f = pq.ParquetFile(io.BytesIO(r.content)); c = [x for x in f.schema.names if re.fullmatch(r'DATE|precipitation_6_hour(_Quality_Code)?|pres_wx_[AM][WU]\d', x)]; A = f.read(c).to_pandas(); break
        except Exception: A = None
    if A is None or 'precipitation_6_hour' not in A: return
    t = pd.to_datetime(A.DATE, errors='coerce'); z = t.dt.round('h'); p = pd.to_numeric(A.precipitation_6_hour, errors='coerce'); ok = p.notna() & (z.dt.hour == 0) & (p >= 0) & (p < 300)
    if 'precipitation_6_hour_Quality_Code' in A: ok &= ~A.precipitation_6_hour_Quality_Code.astype(str).isin(['3', '7'])
    k = ((z[ok] - pd.Timedelta(days=1)).dt.normalize() - T0).dt.days.values; m = (k >= 0) & (k < ND); RS[k[m], i] = p[ok].values[m]
    w = np.zeros(len(A), bool)
    for x in A.columns:
        if x.startswith('pres_wx') and A[x].notna().any(): w |= A[x].fillna('').astype(str).str.contains(SNOW).values
    w = w & ((t - pd.Timedelta(minutes=31)).dt.hour >= 18).values; k = ((t[w] - pd.Timedelta(minutes=31)).dt.normalize() - T0).dt.days.values; k = k[(k >= 0) & (k < ND)]; SN[k.astype(int), i] = True
J = [(i, y) for y in range(2025, 2004, -1) for i in range(len(ST))] + [(i, 2026) for i in range(0)]
with ThreadPoolExecutor(6) as ex:
    for n, _ in enumerate(ex.map(one, J)):
        if n % 1000 == 999: print(n + 1, 'of', len(J), flush=True)
np.savez_compressed('eu_truth.npz', RS=RS, SN=SN); g = ~np.isnan(RS); yr = np.array([(T0 + pd.Timedelta(days=k)).year for k in range(ND)])
for y in range(2005, 2026): m = yr == y; print(y, 'station-evenings', int(g[m].sum()), 'rain >= 12.7 mm', int((RS[m] >= 12.7).sum()), 'snow >= 2.54 mm', int(((RS[m] >= 2.54) & SN[m]).sum()))
