# Hail race vs NOAA SPC - SPC side.
# WIND version. Downloads SPC Day 1 convective outlooks issued at 13 UTC (public archive, spc.noaa.gov) and puts the hail
# probabilities on the same 2.5-degree areas used for our model. Valid 12 UTC that day to 12 UTC next day,
# the same window as the hail-report truth.
# Per area per day: max hail probability anywhere in the area, mean probability over the area, and
# the share of the area inside SPC's significant-hail (2 inch+) hatching.
# Usage: python3 spc_grid.py download 2017 2024   then   python3 spc_grid.py grid 2017 2024
import sys, os, glob, zipfile, io, subprocess, datetime as dtm, numpy as np
MODE, Y0, Y1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
os.makedirs('spc_zip', exist_ok=True)
days = []
d = dtm.date(Y0, 1, 1)
while d <= dtm.date(Y1, 12, 31): days.append(d); d += dtm.timedelta(days=1)
URL = 'https://www.spc.noaa.gov/products/outlook/archive/{y}/day1otlk_{s}_1300-shp.zip'
if MODE == 'download':
    todo = [x for x in days if not os.path.exists(f'spc_zip/{x:%Y%m%d}.zip')]
    lst = '\n'.join(f'{URL.format(y=x.year, s=f"{x:%Y%m%d}")} spc_zip/{x:%Y%m%d}.zip' for x in todo)
    subprocess.run("xargs -P 8 -L 1 sh -c 'curl -s -f --retry 3 -m 120 -o \"$1\" \"$0\" || echo MISSING $1'",
                   shell=True, input=lst, text=True)
    print('have', len(glob.glob('spc_zip/*.zip')), 'of', len(days)); sys.exit()
import shapefile, pyproj, shapely, shapely.geometry as sg
Z = np.load(sorted(glob.glob('layers12/*.npz'))[0]); lat, lon = Z['lat'], Z['lon']; NY, NX = len(lat), len(lon)
# 10 x 10 sample points inside each 2.5-degree area (area centred on the grid point)
off = (np.arange(10) + 0.5) / 10 * 2.5 - 1.25
PLA = (lat[:, None, None, None] + off[None, None, :, None] + 0 * off[None, None, None, :]) + 0 * lon[None, :, None, None]
PLO = (lon[None, :, None, None] + off[None, None, None, :] + 0 * off[None, None, :, None]) + 0 * lat[:, None, None, None]
def load(zbytes, kind):
    zf = zipfile.ZipFile(io.BytesIO(zbytes)); names = zf.namelist()
    shp = [n for n in names if n.endswith(f'_{kind}.shp')]
    if not shp: return None
    base = shp[0][:-4]
    r = shapefile.Reader(shp=io.BytesIO(zf.read(base + '.shp')), dbf=io.BytesIO(zf.read(base + '.dbf')))
    prj = zf.read(base + '.prj').decode() if base + '.prj' in names else None
    out = []
    for s, rec in zip(r.shapes(), r.records()):
        if s.shapeType == 0 or not s.points: continue
        dn = rec[0]
        try: dn = float(dn)
        except: dn = 10.0 if str(dn).upper().startswith('SIG') else 0.0
        out.append((dn, sg.shape(s.__geo_interface__)))
    return out, prj
TR = {}
def proj_points(prj):
    if prj not in TR:
        crs = pyproj.CRS.from_wkt(prj) if prj else pyproj.CRS('EPSG:4326')
        tr = pyproj.Transformer.from_crs('EPSG:4326', crs, always_xy=True)
        TR[prj] = tr.transform(((PLO.ravel() + 180) % 360) - 180, PLA.ravel())   # longitudes as -180..180
    return TR[prj]
pmax = np.full((len(days), NY, NX), np.nan, np.float32); pmean = pmax.copy(); sig = pmax.copy()
for i, x in enumerate(days):
    f = f'spc_zip/{x:%Y%m%d}.zip'
    if not os.path.exists(f) or os.path.getsize(f) < 200: continue
    try:
        zb = open(f, 'rb').read(); h = load(zb, 'wind'); s = load(zb, 'sigwind')
    except Exception as e:
        print(x, 'bad file', e); continue
    if h is None: continue                       # no hail layer in file -> treat as missing
    prob = np.zeros(PLA.size, np.float32)
    if h[0]:
        X, Yp = proj_points(h[1])
        for dn, g in h[0]:
            inside = shapely.contains_xy(g, X, Yp); prob = np.where(inside, np.maximum(prob, dn / 100.0), prob)
    sg_in = np.zeros(PLA.size, np.float32)
    if s is not None and s[0]:
        X, Yp = proj_points(s[1])
        for dn, g in s[0]:
            if dn > 0: sg_in = np.maximum(sg_in, shapely.contains_xy(g, X, Yp).astype(np.float32))
    pr = prob.reshape(NY, NX, 100); sr = sg_in.reshape(NY, NX, 100)
    pmax[i] = pr.max(-1); pmean[i] = pr.mean(-1); sig[i] = sr.mean(-1)
    if i % 365 == 0: print(x, flush=True)
np.savez_compressed(f'spc_wind_{Y0}_{Y1}.npz', days=np.array([f'{x:%Y-%m-%d}' for x in days]), pmax=pmax, pmean=pmean, sig=sig)
print('days with outlook', int((~np.isnan(pmax[:, 0, 0])).sum()), 'of', len(days))
