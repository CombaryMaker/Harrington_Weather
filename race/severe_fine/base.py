# truth and SPC outlooks for hail and thunderstorm wind on the 40-km points (same points and definition as the tornado race: a report within 25 miles). -> base.npz   Michael Hugh Harrington. Patent Pending. Measured values only.
import numpy as np, csv, io, zipfile, datetime as dtm, pyproj, shapefile, shapely, shapely.geometry as sg, requests, os, time; from concurrent.futures import ThreadPoolExecutor
P = pyproj.Proj(proj='lcc', lat_1=38.5, lat_2=38.5, lat_0=38.5, lon_0=-97.5, R=6371229); T = np.load('../torn/base.npz'); lat, lon, jj, ii, days = (T[k] for k in ('lat', 'lon', 'jj', 'ii', 'days')); PX, PY = P(lon, lat); n = len(lat); D = [dtm.date.fromordinal(int(d)) for d in days]; IX = {d: i for i, d in enumerate(D)}
K = ['hail', 'sighail', 'wind', 'sigwind']; Y = {k: np.zeros((len(D), n), bool) for k in K}; Q = {k: np.zeros((len(D), n), bool) for k in K}; C = {k: np.zeros((366, n), np.float32) for k in K}   # Y within 25 miles; Q in the point's own 39-km cell; C climatology counts 1995-2017
from scipy.spatial import cKDTree; tree = cKDTree(np.c_[PX, PY]); seen = {k: set() for k in K}
def mark(k, day, lo, la):
    x = P(lo, la); q = tree.query_ball_point(x, 40234); i = IX.get(day)
    if i is not None: Y[k][i, q] = True; dd, a = tree.query(x); Q[k][i, a] |= dd < 28000
    if 1995 <= day.year <= 2017: new = [a for a in q if (day, a) not in seen[k]]; seen[k].update((day, a) for a in new); C[k][min(day.timetuple().tm_yday, 366) - 1, new] += 1
def rows(k):
    for r in csv.DictReader(io.TextIOWrapper(zipfile.ZipFile(f'raw/{k[0]}.zip').open(zipfile.ZipFile(f'raw/{k[0]}.zip').namelist()[0]))): yield r
    for r in csv.DictReader(open(f'raw/2025_{k}.csv')):
        if r['date'] >= '2025': yield r
cnt = {}
for k, big in (('hail', 2.0), ('wind', 65.0)):
    for r in rows(k):
        if int(r['yr']) < 1995: continue
        try: lo, la, m = float(r['slon']), float(r['slat']), float(r['mag'])
        except ValueError: continue
        if la == 0 or lo == 0: continue
        if k == 'hail' and m < 1: continue
        t = dtm.datetime.fromisoformat(r['date'] + ' ' + r['time']) + dtm.timedelta(hours={'3': 6, '9': 0}.get(r['tz'], 6)); day = (t - dtm.timedelta(hours=12)).date(); mark(k, day, lo, la); cnt[k, day.year] = cnt.get((k, day.year), 0) + 1
        if m >= big: mark('sig' + k, day, lo, la); cnt['sig' + k, day.year] = cnt.get(('sig' + k, day.year), 0) + 1
S = requests.Session(); os.makedirs('rep', exist_ok=True); T26 = [d for d in D if d.year == 2026]; REP = np.ones(len(D), bool)
def rep(a):
    d, k = a; f = f'rep/{d:%y%m%d}_{k}.csv'
    if not os.path.exists(f):
        for q in range(5):
            try:
                r = S.get(f'https://www.spc.noaa.gov/climo/reports/{d:%y%m%d}_rpts_{k}.csv', timeout=60); open(f, 'w').write(r.text if r.ok else 'MISSING'); break
            except Exception: time.sleep(2)
    return open(f).read()
unk = 0; known = 0
for k, col, big in (('hail', 'Size', 200), ('wind', 'Speed', 65)):
    for d, t in zip(T26, ThreadPoolExecutor(6).map(rep, [(d, k) for d in T26])):
        if t.startswith('MISSING') or 'Lat' not in t: REP[IX[d]] = False; continue
        for r in csv.DictReader(io.StringIO(t)):
            try: lo, la = float(r['Lon']), float(r['Lat'])
            except Exception: continue
            v = r[col] or ''; v = float(v) if v.strip().isdigit() else np.nan; unk += (k == 'wind') and v != v; known += (k == 'wind') and v == v
            if k == 'hail' and not v >= 100: continue
            mark(k, d, lo, la); cnt[k, 2026] = cnt.get((k, 2026), 0) + 1
            if v >= big: mark('sig' + k, d, lo, la); cnt['sig' + k, 2026] = cnt.get(('sig' + k, 2026), 0) + 1
print('2026 wind reports with a speed', known, 'without', unk, '| days without file', int((~REP).sum()))
for y in range(2018, 2027): print(y, {k: cnt.get((k, y), 0) for k in K})
TR = {}
def pts(prj):
    if prj not in TR: TR[prj] = pyproj.Transformer.from_crs('EPSG:4326', pyproj.CRS.from_wkt(prj) if prj else 'EPSG:4326', always_xy=True).transform(lon, lat)
    return TR[prj]
def outlook(f, W):
    try: z = zipfile.ZipFile(f)
    except Exception: return None
    N = z.namelist(); out = np.zeros((2, n), np.float32); got = False
    for s in [x for x in N if x.endswith('.shp') and W in x.lower()]:
        b = s[:-4]; r = shapefile.Reader(shp=io.BytesIO(z.read(s)), dbf=io.BytesIO(z.read(b + '.dbf'))); xy = pts(z.read(b + '.prj').decode() if b + '.prj' in N else None); sig = ('sig' + W) in b.lower() or 'cig' in b.lower(); got |= not sig
        for sh, rec in zip(r.shapes(), r.records()):
            if sh.shapeType == 0 or not sh.points: continue
            v = str(rec.as_dict().get('DN', rec[0])); lab = str(rec.as_dict().get('LABEL', '')); g = sg.shape(sh.__geo_interface__); m = shapely.contains_xy(g if g.is_valid else g.buffer(0), *xy)
            try: p = float(lab) if lab and lab.replace('.', '', 1).isdigit() else float(v) / 100
            except ValueError: p = 0
            if sig or 'SIG' in lab.upper() or 'CIG' in lab.upper(): dg = [c for c in lab if c.isdigit()]; out[1][m] = np.maximum(out[1][m], float(dg[0]) if dg and 'CIG' in lab.upper() else 1.0)
            else: out[0][m] = np.maximum(out[0][m], p if p <= 1 else p / 100)
    return out if got else None
O = {f'{w}_{k}': np.full((len(D), 2, n), np.nan, np.float32) for w in ('hail', 'wind') for k in ('d1_1200', 'd1_1300', 'd2_1730')}
for i, d in enumerate(D):
    for q in O:
        w, k = q.split('_', 1); f = f'../torn/spc/{d:%Y%m%d}_{k}.zip'
        if os.path.exists(f):
            v = outlook(f, w)
            if v is not None: O[q][i] = v
np.savez_compressed('base.npz', days=days, jj=jj, ii=ii, lat=lat, lon=lon, rep=REP, **{'y_' + k: Y[k] for k in K}, **{'q_' + k: Q[k] for k in K}, **{'c_' + k: C[k] for k in K}, **O)
yr = np.array([d.year for d in D]); m = np.array([np.nanmax(np.r_[0, O['hail_d1_1200'][i, 0], O['wind_d1_1200'][i, 0]]) for i in range(len(D))])
for y in range(2018, 2027): w = yr == y; print(y, 'event points', {k: int(Y[k][w].sum()) for k in K}, 'days with SPC', {k: int((~np.isnan(v[w, 0, 0])).sum()) for k, v in O.items()}, 'max', {k: float(np.nanmax(v[w, 1])) for k, v in O.items()}, 'days 5%+', int((m[w] >= .05).sum()), '15%+', int((m[w] >= .15).sum()))
