# grid, truth, SPC outlooks and Nadocast on the 40-km points. -> base.npz      Michael Hugh Harrington. Patent Pending. Measured values only.
import numpy as np, csv, glob, os, io, zipfile, datetime as dtm, pyproj, shapefile, shapely, shapely.geometry as sg, eccodes, sys, urllib.request
from shapely.prepared import prep
P = pyproj.Proj(proj='lcc', lat_1=38.5, lat_2=38.5, lat_0=38.5, lon_0=-97.5, R=6371229); x0, y0 = P(-122.719528, 21.138123); X = x0 + 3000 * (np.arange(138) * 13 + 6); Y = y0 + 3000 * (np.arange(81) * 13 + 6); XX, YY = np.meshgrid(X, Y); LON, LAT = P(XX, YY, inverse=True)
if not os.path.exists('us.json'): urllib.request.urlretrieve('https://raw.githubusercontent.com/PublicaMundi/MappingAPI/master/data/geojson/us-states.json', 'us.json')
import json; ok = [sg.shape(f['geometry']).buffer(0) for f in json.load(open('us.json'))['features'] if f['properties']['name'] not in ('Alaska', 'Hawaii', 'Puerto Rico')]; US = shapely.union_all(ok); IN = shapely.contains_xy(US, LON, LAT); jj, ii = np.nonzero(IN); print('points', len(jj)); PX, PY = XX[IN], YY[IN]
D = [dtm.date(2018, 7, 1) + dtm.timedelta(k) for k in range(3075)]; D = [d for d in D if d <= dtm.date(2026, 11, 30)]; IX = {d: i for i, d in enumerate(D)}; n = len(jj); Yt = np.zeros((len(D), n), bool); Ys = Yt.copy()
def mark(A, day, a, b):
    if day not in IX: return
    L = np.array([P(*a), P(*b)]); v = L[1] - L[0]; t = np.clip(((PX - L[0, 0]) * v[0] + (PY - L[0, 1]) * v[1]) / max(v @ v, 1), 0, 1); A[IX[day]] |= np.hypot(PX - L[0, 0] - t * v[0], PY - L[0, 1] - t * v[1]) <= 40234
c = 0
for r in csv.DictReader(open('torn_1950_2025.csv')):
    if int(r['yr']) < 2018: continue
    t = dtm.datetime.fromisoformat(r['date'] + ' ' + r['time']) + dtm.timedelta(hours={'3': 6, '9': 0}.get(r['tz'], 6)); day = (t - dtm.timedelta(hours=12)).date(); a = (float(r['slon']), float(r['slat'])); b = (float(r['elon']), float(r['elat']));
    if a[0] == 0 or a[1] == 0: continue
    if b[0] == 0 or b[1] == 0: b = a
    mark(Yt, day, a, b); c += 1
    if int(r['mag']) >= 2: mark(Ys, day, a, b)
print('tornado rows', c)
from concurrent.futures import ThreadPoolExecutor; import requests, time; S = requests.Session()
def rep(d):
    f = f'rep/{d:%y%m%d}.csv'
    if not os.path.exists(f):
        for k in range(5):
            try:
                r = S.get(f'https://www.spc.noaa.gov/climo/reports/{d:%y%m%d}_rpts_torn.csv', timeout=60)
                if r.status_code == 404: r = S.get(f'https://www.spc.noaa.gov/climo/reports/{d:%y%m%d}_rpts_raw_torn.csv', timeout=60)
                open(f, 'w').write(r.text if r.ok else 'MISSING'); break
            except Exception: time.sleep(2)
    return open(f).read()
os.makedirs('rep', exist_ok=True); REP = np.ones(len(D), bool); T26 = [d for d in D if d.year == 2026]; q = 0
for d, t in zip(T26, ThreadPoolExecutor(6).map(rep, T26)):
    if t.startswith('MISSING') or 'Lat' not in t: REP[IX[d]] = False; continue
    for r in csv.DictReader(io.StringIO(t)):
        try: a = (float(r['Lon']), float(r['Lat']))
        except Exception: continue
        mark(Yt, d, a, a); q += 1
print('2026 reports', q, 'days without file', int((~REP).sum()))
TR = {}
def pts(prj):
    if prj not in TR: TR[prj] = pyproj.Transformer.from_crs('EPSG:4326', pyproj.CRS.from_wkt(prj) if prj else 'EPSG:4326', always_xy=True).transform(LON[IN], LAT[IN])
    return TR[prj]
def outlook(f):
    """tornado chance at each point, and inside the significant area or not"""
    try: z = zipfile.ZipFile(f)
    except Exception: return None
    N = z.namelist(); out = np.zeros((2, n), np.float32); got = False
    for s in [x for x in N if x.endswith('.shp') and ('torn' in x.lower() or 'cigtorn' in x.lower())]:
        b = s[:-4]; r = shapefile.Reader(shp=io.BytesIO(z.read(s)), dbf=io.BytesIO(z.read(b + '.dbf'))); xy = pts(z.read(b + '.prj').decode() if b + '.prj' in N else None); sig = ('sigtorn' in b.lower()) or ('cig' in b.lower()); got |= not sig
        for sh, rec in zip(r.shapes(), r.records()):
            if sh.shapeType == 0 or not sh.points: continue
            v = str(rec.as_dict().get('DN', rec[0])); lab = str(rec.as_dict().get('LABEL', '')); g = sg.shape(sh.__geo_interface__); m = shapely.contains_xy(g if g.is_valid else g.buffer(0), *xy)
            try: p = float(lab) if lab and lab.replace('.', '', 1).isdigit() else float(v) / 100
            except ValueError: p = 0
            if sig or 'SIG' in lab.upper() or 'CIG' in lab.upper(): lvl = 1.0; dg = [c for c in lab if c.isdigit()]; out[1][m] = np.maximum(out[1][m], float(dg[0]) if dg and 'CIG' in lab.upper() else lvl)
            else: out[0][m] = np.maximum(out[0][m], p if p <= 1 else p / 100)
    return out if got else None
O = {k: np.full((len(D), 2, n), np.nan, np.float32) for k in ('d1_1200', 'd1_1300', 'd1_1630', 'd2_1730')}
for i, d in enumerate(D):
    for k in O:
        f = f'spc/{d:%Y%m%d}_{k}.zip'
        if os.path.exists(f):
            v = outlook(f)
            if v is not None: O[k][i] = v
NK = ['t0z_tornado', 't0z_tornado_abs_calib', 't0z_sig_tornado', 't0z_sig_tornado_abs_calib', 't0z_wind', 't0z_hail', 't12z_tornado', 't12z_tornado_abs_calib']; ND = np.full((len(D), len(NK), n), np.nan, np.float32); near = {}
for i, d in enumerate(D):
    for q, k in enumerate(NK):
        f = f'nado/{d:%Y%m%d}_{k}.grib2'
        if not os.path.exists(f): continue
        g = eccodes.codes_grib_new_from_file(open(f, 'rb')); key = (eccodes.codes_get(g, 'numberOfValues'), eccodes.codes_get(g, 'latitudeOfFirstGridPointInDegrees'))
        if key not in near:
            from scipy.spatial import cKDTree; la, lo = eccodes.codes_get_array(g, 'latitudes'), eccodes.codes_get_array(g, 'longitudes'); near[key] = cKDTree(np.c_[P((lo + 180) % 360 - 180, la)]).query(np.c_[PX, PY]); print('Nadocast grid', key, 'largest distance to a point, km', near[key][0].max() / 1000)
        v = eccodes.codes_get_values(g); eccodes.codes_release(g); ND[i, q] = v[near[key][1]]
np.savez_compressed('base.npz', days=np.array([d.toordinal() for d in D]), jj=jj, ii=ii, lat=LAT[IN], lon=LON[IN], y=Yt, sig=Ys, rep=REP, nado=ND, nk=np.array(NK), **O)
yr = np.array([d.year for d in D])
for y in range(2018, 2027): w = yr == y; print(y, 'days', w.sum(), 'event points', int(Yt[w].sum()), 'EF2+', int(Ys[w].sum()), '| days with SPC', {k: int((~np.isnan(v[w, 0, 0])).sum()) for k, v in O.items()}, '| Nadocast', [int((~np.isnan(ND[w, q, 0])).sum()) for q in range(len(NK))], 'Nadocast max %.2f' % (np.nanmax(ND[w, 0]) if (~np.isnan(ND[w, 0])).any() else -1), 'SPC max', np.nanmax(O['d1_1300'][w, 0]))
