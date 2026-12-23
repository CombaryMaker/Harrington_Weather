# European stations that report the 6-hour rain total of 18-24 UTC in the 00 UTC report (WMO region VI practice). Measured values only.
import json, io, sys, numpy as np, pandas as pd, requests, collections
from concurrent.futures import ThreadPoolExecutor
S = requests.Session(); B = 'https://noaa-ghcnh-pds.s3.amazonaws.com/'; o = json.load(open('eu_files.json')); st = pd.read_csv('stn.csv').set_index('GHCN_ID')
F = [k for c in o for k, _ in o[c] if k.split('GHCNh_')[1][2] == 'M']; print('WMO stations with a 2024 file', len(F))
def one(k):
    s = k.split('GHCNh_')[1][:11]
    if s not in st.index or not (35 <= st.LATITUDE[s] <= 71.4 and -24.9 <= st.LONGITUDE[s] <= 41.9): return None
    for _ in range(3):
        try: b = S.get(B + k, timeout=60).content; break
        except Exception: b = None
    try: A = pd.read_parquet(io.BytesIO(b))
    except Exception as e: return None
    t = pd.to_datetime(A['DATE'], errors='coerce'); p = pd.to_numeric(A['precipitation_6_hour'], errors='coerce') if 'precipitation_6_hour' in A else pd.Series(np.nan, index=A.index)
    z = t.dt.round('h'); m = p.notna(); h = z.dt.hour
    r = dict(sid=s, lat=st.LATITUDE[s], lon=st.LONGITUDE[s], elev=st.ELEVATION[s], name=st.NAME[s], n00=int(z[m & (h == 0)].nunique()), n06=int(z[m & (h == 6)].nunique()), n12=int(z[m & (h == 12)].nunique()), n12h06=int(pd.to_numeric(A.get('precipitation_12_hour'), errors='coerce').notna().sum()) if 'precipitation_12_hour' in A else 0, big=int((p[m & (h == 0)] >= 12.7).sum()), nT=int(z[A['temperature'].notna()].nunique()))
    return r
if __name__ == '__main__':
    with ThreadPoolExecutor(12) as ex: R = [r for r in ex.map(one, F) if r]
    D = pd.DataFrame(R); D.to_csv('eu_all.csv', index=False); D['c'] = D.sid.str[:2]; g = D[D.n00 >= 300]
    print(len(D), 'with >=300 evenings', len(g)); print(D.groupby('c').agg(n=('sid', 'size'), good=('n00', lambda x: int((x >= 300).sum())), med=('n00', 'median'), n06=('n06', 'median')).T.to_string()); print('events >= 12.7 mm:', g.big.sum(), 'of', g.n00.sum())
