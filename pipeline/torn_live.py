# Harrington Weather - today's tornado forecast: chance of a tornado within 25 miles, 12 UTC to 12 UTC. Michael Hugh Harrington. Patent Pending. Measured model outputs only.
# Version L of race/tornado (rules 13-15): NOAA's HRRR runs of 00, 06 and 11 UTC, SPC's EARLY outlooks (06 UTC today, Day 2 of yesterday) as an input, place and season.
# The input calculations are those of race/tornado (hrrr40.py, hfeats.py, ideas.py, live1.py), checked number by number against them (race_results/tornado/REPLAY-app-code.txt).
# Usage: python torn_live.py <day> <models/tornado.joblib> <race/cells/stations.csv> <out csv for the large cells> <out csv for the small cells>
import csv, hashlib, io, os, sys, time, zipfile, warnings, datetime as dtm; from concurrent.futures import ThreadPoolExecutor
import numpy as np, joblib, requests, eccodes, pyproj, shapefile, shapely, shapely.geometry as sg
from scipy.ndimage import gaussian_filter, maximum_filter, convolve
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from plain_trees import raw
warnings.filterwarnings('ignore'); S = requests.Session(); S.mount('https://', requests.adapters.HTTPAdapter(pool_connections=20, pool_maxsize=20))
logit = lambda p: np.log(np.clip(p, 1e-5, 1 - 1e-5) / (1 - np.clip(p, 1e-5, 1 - 1e-5)))
def get(u, a=None, b=''):
    for k in range(4):
        try:
            r = S.get(u, headers={} if a is None else {'Range': f'bytes={a}-{b}'}, timeout=60)
            if r.status_code == 404: return None
            r.raise_for_status(); return r.content
        except Exception: time.sleep(1.5 * (k + 1))
# ---------- NOAA HRRR, pooled from 3 km to blocks of 39 km ----------
ENV = [('CAPE', '90-0 mb'), ('CIN', '90-0 mb'), ('CAPE', '180-0 mb'), ('HLCY', '1000-0 m'), ('HLCY', '3000-0 m'), ('VUCSH', '0-6000 m'), ('VVCSH', '0-6000 m'), ('VUCSH', '0-1000 m'), ('VVCSH', '0-1000 m'), ('HGT', 'level of adiabatic'), ('DPT', '2 m above'), ('TMP', '2 m above')]
UH = [('MXUPHL', '5000-2000'), ('MXUPHL', '3000-0')]
def dec(m):
    g = eccodes.codes_new_from_message(m); v = eccodes.codes_get_values(g).astype(np.float32); eccodes.codes_release(g); v = v.reshape(1059, 1799)[:1053, :1794]; v[(v > 1e19) | (v < -1e19)] = 0; return v.reshape(81, 13, 138, 13)
def pick(u, W, how):
    i = get(u + '.idx'); out = [None] * len(W)
    if i is None: return out
    L = [x.split(':') for x in i.decode().strip().split('\n')]
    for q, (n_, lv) in enumerate(W):
        k = [k for k, x in enumerate(L) if len(x) > 5 and x[3] == n_ and x[4].startswith(lv)]
        if not k: continue
        m = get(u, int(L[k[0]][1]), int(L[k[0] + 1][1]) - 1 if k[0] + 1 < len(L) else '')
        try: v = dec(m)
        except Exception: continue
        out[q] = v.max((1, 3)) if how == 'max' else np.stack([v.mean((1, 3)), v.max((1, 3)) if n_ in ('CAPE', 'HLCY') else v.min((1, 3))])
    return out
def storm_model(d):
    url = lambda run, vh: f'https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{d:%Y%m%d}/conus/hrrr.t{run:02d}z.wrfsfcf{vh - run:02d}.grib2'
    Z = [(r, h) for r in (0, 6, 11) for h in range(15, 31) if h - r <= (18 if r == 11 else 36)]; u = np.full((3, 16, 2, 81, 138), np.nan, np.float32); e = np.full((4, len(ENV), 2, 81, 138), np.nan, np.float32)
    def env(j): h = (18, 21, 24, 27)[j]; v = pick(url(11, h), ENV, 'mean'); return pick(url(6, h), ENV, 'mean') if all(x is None for x in v) else v
    with ThreadPoolExecutor(8) as ex:
        for (r, h), v in zip(Z, ex.map(lambda a: pick(url(*a), UH, 'max'), Z)):
            for q in range(2):
                if v[q] is not None: u[(0, 6, 11).index(r), h - 15, q] = v[q]
        for j, v in enumerate(ex.map(env, range(4))):
            for q in range(len(ENV)):
                if v[q] is not None: e[j, q] = v[q]
    if np.isnan(u[2, :15, 0]).any() or np.isnan(e[:, 0, 0]).any() or np.isnan(u[:2, :, 0]).all((1, 2, 3)).any(): raise SystemExit('NOAA HRRR runs not complete')
    return np.round(np.nan_to_num(u, nan=-1) * 4).clip(-4, 32000).astype(np.int16), e.astype(np.float16)
# ---------- SPC outlook shapes ----------
def outlook(b, lat, lon, word='torn'):
    """SPC's chance (tornado, or the kind named by word) at each point, and inside the marked significant area or not; None if the file is not there"""
    if b is None: return None
    try: z = zipfile.ZipFile(io.BytesIO(b))
    except Exception: return None
    N = z.namelist(); out = np.zeros((2, len(lat)), np.float32); got = False
    for s in [x for x in N if x.endswith('.shp') and word in x.lower()]:
        b = s[:-4]; r = shapefile.Reader(shp=io.BytesIO(z.read(s)), dbf=io.BytesIO(z.read(b + '.dbf'))); prj = z.read(b + '.prj').decode() if b + '.prj' in N else 'EPSG:4326'; xy = pyproj.Transformer.from_crs('EPSG:4326', pyproj.CRS.from_user_input(prj), always_xy=True).transform(lon, lat); sig = 'sig' + word in b.lower() or 'cig' in b.lower(); got |= not sig
        for sh, rec in zip(r.shapes(), r.records()):
            if sh.shapeType == 0 or not sh.points: continue
            v = str(rec.as_dict().get('DN', rec[0])); lab = str(rec.as_dict().get('LABEL', '')); g = sg.shape(sh.__geo_interface__); m = shapely.contains_xy(g if g.is_valid else g.buffer(0), *xy)
            try: p = float(lab) if lab and lab.replace('.', '', 1).isdigit() else float(v) / 100
            except ValueError: p = 0
            if sig or 'SIG' in lab.upper() or 'CIG' in lab.upper(): dg = [c for c in lab if c.isdigit()]; out[1][m] = np.maximum(out[1][m], float(dg[0]) if dg and 'CIG' in lab.upper() else 1.0)
            else: out[0][m] = np.maximum(out[0][m], p if p <= 1 else p / 100)
    return out if got else None
# ---------- inputs ----------
yy, xx = np.mgrid[-10:11, -10:11]; r_ = np.hypot(yy, xx); az = (np.round(np.degrees(np.arctan2(xx, yy)) / 45).astype(int)) % 8; RING = [((r_ > a) & (r_ <= b) & (az == q)).astype(np.float32) for a, b in ((1.5, 4), (4, 9)) for q in range(8)]      # 60-160 and 160-350 km, eight directions
class Day:
    def __init__(s, M, d, u, e, d1, d2):
        s.jj, s.ii, s.lat, s.lon, s.n = M['jj'], M['ii'], M['lat'], M['lon'], len(M['jj']); s.mask = np.zeros((81, 138), np.float32); s.mask[s.jj, s.ii] = 1; s.d = d; s.doy = d.timetuple().tm_yday; s.lc = M['clim'][min(s.doy, 366) - 1]; s.u, s.e, s.d1, s.d2 = u, e, d1, d2
    def grid(s, v): g = np.zeros((81, 138), np.float32); g[s.jj, s.ii] = np.nan_to_num(v); return g
    def smooth(s, v, k): return (gaussian_filter(s.grid(v), k) / np.maximum(gaussian_filter(s.mask, k), 1e-3))[s.jj, s.ii]
    def far(s):
        n, jj, ii, M_ = s.n, s.jj, s.ii, s.mask; g = s.grid(s.d1[0]); h = s.grid(np.minimum(s.d1[1], 2)); miss = s.d2 is None; G2 = s.grid(np.zeros(n) if miss else s.d2[0]); f = lambda v, k: (gaussian_filter(v, k) / np.maximum(gaussian_filter(M_, k), .05))[jj, ii]
        o = [g[jj, ii]] + [f(g, k) for k in (1, 2, 4)] + [h[jj, ii], gaussian_filter(h, 1)[jj, ii], maximum_filter(g, 9)[jj, ii], np.full(n, g.max()), np.full(n, np.log1p((g >= .05).sum()))] + [np.full(n, np.nan) if miss else x for x in (G2[jj, ii], gaussian_filter(G2, 2)[jj, ii], np.full(n, G2.max()))]
        o += [(convolve(g, k, mode='constant') / np.maximum(convolve(M_, k, mode='constant'), 1))[jj, ii] - g[jj, ii] for k in RING]
        return np.stack(o + [s.lc, s.lat, s.lon, np.full(n, np.cos(2 * np.pi * s.doy / 365)), np.full(n, np.sin(2 * np.pi * s.doy / 365))], 1).astype(np.float32)
    def rotation(s):
        """rotation of the storms in three runs (time-lagged), tornado environment, both matched hour by hour, several area sizes"""
        u = s.u.astype(np.float32) / 4; e = s.e.astype(np.float32); u[u < 0] = np.nan; o, nm = [], []; G = lambda v, k: gaussian_filter(np.nan_to_num(v), k) if k else np.nan_to_num(v)
        def add(k, v): o.append(v[s.jj, s.ii]); nm.append(k)
        N = np.nan_to_num; cap, cin, s1, s3 = N(e[:, 0, 0]), N(e[:, 1, 0]), N(e[:, 3, 0]), N(e[:, 4, 0]); sh6 = np.hypot(e[:, 5, 0], e[:, 6, 0]); sh1 = np.hypot(e[:, 7, 0], e[:, 8, 0]); td, t = e[:, 10, 0], e[:, 11, 0]; lcl = 125 * np.maximum(t - td, 0); cm, sm = N(e[:, 0, 1]), N(e[:, 3, 1]); wsh = np.where(sh6 < 12.5, 0, np.minimum(sh6 / 20, 1.5)); lc_ = np.clip((2000 - lcl) / 1000, 0, 1)
        stp = N(np.clip(cap, 0, 6000) / 1500 * lc_ * np.clip(s1, 0, 900) / 150 * wsh * np.clip((200 + cin) / 150, 0, 1)); stx = N(np.clip(cm, 0, 6000) / 1500 * lc_ * np.clip(sm, 0, 900) / 150 * wsh)
        for q, h in enumerate(('18', '21', '00', '03')): add('stp' + h, stp[q])
        for k in (1, 3): add(f'stpmax_s{k}', G(stp.max(0), k))
        add('stpx', stx.max(0)); add('capemax', cap.max(0)); add('cinbest', cin.max(0)); add('srh1max', s1.max(0)); add('srh3max', s3.max(0)); add('shear6max', N(sh6).max(0)); add('shear1max', N(sh1).max(0)); add('tdmax', N(td).max(0)); add('lclmin', np.nan_to_num(lcl, nan=3000).min(0)); add('dtd', N(td[2] - td[0])); add('ehi', (np.clip(cap, 0, 6000) * np.clip(s1, 0, 900) / 160000).max(0))
        EH = np.stack([stp[min(int(round((h - 18) / 3)), 3) if h >= 18 else 0] for h in range(15, 31)])
        for f, F, T in ((0, 'uh25', (25, 75, 150)), (1, 'uh03', (15, 40, 80))):
            M = np.nanmax(np.where(np.isnan(u[:, :, f]), -1, u[:, :, f]), 1); have = [k for k in range(3) if (M[k] >= 0).any()] or [0]; M = np.maximum(M, 0); add(F + '_11', M[2]); add(F + '_mean', M[have].mean(0)); add(F + '_min', M[have].min(0))
            for thr in T:
                for k_ in (1, 2, 4): add(f'{F}_p{thr}_s{k_}', np.mean([G((M[k] >= thr).astype(np.float32), k_) for k in have], 0))
            m = np.stack([np.nanmax(N(u[k, :, f]) * np.minimum(EH, 8), 0) for k in have]); p = np.stack([np.nanmax(N(u[k, :, f]) * (EH >= 1), 0) for k in have])
            for k_ in (0, 1, 2, 4): add(f'{F}xstp_s{k_}', G(np.log1p(m).mean(0), k_))
            for k_ in (1, 2): add(f'{F}|stp1_s{k_}', np.mean([G((x >= T[1]).astype(np.float32), k_) for x in p], 0))
            n_h = np.stack([(N(u[k, :, f]) >= T[1]).sum(0) for k in have]).mean(0); add(F + '_hours', G(n_h, 1)); add(F + '_night', np.nanmax(N(u[have][:, 9:, f]), (0, 1)))
        add('day_uh', np.full((81, 138), np.log1p((N(u[:, :, 0]).max((0, 1)) >= 75).sum()))); add('day_stp', np.full((81, 138), np.log1p((stp.max(0) >= 1).sum()))); s.names = nm; return np.stack(o, 1).astype(np.float32)
    def ideas(s):
        """neighbouring weather in eight directions, air layers and shear angles, portions of the storm area (the global signals of the research are not used: columns left empty)"""
        u = np.maximum(s.u.astype(np.float32) / 4, 0); e = np.nan_to_num(s.e.astype(np.float32)); o = []; add = lambda v: o.append(v[s.jj, s.ii]); cap, cin, s1 = e[:, 0, 0], e[:, 1, 0], e[:, 3, 0]; U6, V6, U1, V1 = e[:, 5, 0], e[:, 6, 0], e[:, 7, 0], e[:, 8, 0]; sh = np.hypot(U6, V6); lcl = 125 * np.maximum(e[:, 11, 0] - e[:, 10, 0], 0); stp = np.clip(cap, 0, 6000) / 1500 * np.clip((2000 - lcl) / 1000, 0, 1) * np.clip(s1, 0, 900) / 150 * np.where(sh < 12.5, 0, np.minimum(sh / 20, 1.5)) * np.clip((200 + cin) / 150, 0, 1)
        A = np.log1p(stp.max(0)); R = np.log1p(u[:, :, 0].max(1).mean(0))
        for v in (A, R):
            for k in RING: add(convolve(v, k) / k.sum() - v)
        o += [np.full(s.n, np.nan)] * 7
        t = stp.argmax(0); T = lambda f: np.take_along_axis(f, t[None], 0)[0]; a6, a1 = np.arctan2(T(V6), T(U6)), np.arctan2(T(V1), T(U1)); add(np.cos(a1 - a6)); add(np.sin(a1 - a6)); add(np.cos(a6)); add(np.sin(a6)); add(T(np.hypot(U1, V1)) / np.maximum(T(sh), 3)); add(T(e[:, 4, 0]) - T(s1)); add((e[3, 10, 0] - e[0, 10, 0])); add((e[3, 3, 0] - e[0, 3, 0])); add(t.astype(np.float32)); add(e[:, 2, 0].max(0) - cap.max(0))
        w = np.log1p(np.nan_to_num(u).max(1)[:, 0].mean(0)) + A; w = np.maximum(w - .5, 0) + 1e-4; Y_, X_ = np.mgrid[0:81, 0:138].astype(np.float32)
        for k in (4, 9): g = lambda v: gaussian_filter(v, k); W = g(w); mx, my = g(w * X_) / W - X_, g(w * Y_) / W - Y_; ux, uy = g(w * T(U6)) / W, g(w * T(V6)) / W; m = np.maximum(np.hypot(ux, uy), 1); add((mx * ux + my * uy) / m); add((-mx * uy + my * ux) / m); add(np.log(W)); add(w / W); add(maximum_filter(w, 2 * k + 1) - w)
        return np.stack(o, 1).astype(np.float32)
    def start(s, L):
        """SPC's early outlook, smoothed and re-tuned; the forecast itself on days without a tornado area in it"""
        g = s.smooth(s.d1[0], 1.0); h = s.smooth(np.minimum(s.d1[1], 1), 1.0); X = np.column_stack([logit(np.maximum(g, .001)), g, h, s.lc, np.full(s.n, float(s.d1[0].max() == 0))]); return (X - L['mean']) / L['std'] @ L['coef'] + L['b']
def forecast(M, d, d1, d2, model=storm_model, inputs=False):
    s = Day(M, d, None, None, d1, d2); z = s.start(M['start']); X = l = None
    if d1[0].max() > 0:
        s.u, s.e = model(d); F, H, I = s.far(), s.rotation(), s.ideas(); q = s.names.index; l = (F[:, 3] > .002) | (H[:, q('uh25_p25_s4')] > .02) | (H[:, q('stpmax_s3')] > .15) | (H[:, q('uh03_p15_s4')] > .02); X = np.concatenate([F, H, I], 1)[l]; x = X[:, M['cols']]
        C = np.stack([np.where(np.isnan(x[:, c]), 0, 1 + np.searchsorted(E, x[:, c], side='right')) for c, E in enumerate(M['edges'])], 1); z = z.copy(); z[l] += np.mean([raw(t, C) for t in M['trees']], 0)
    return (z, X, l) if inputs else z
P_ = pyproj.Proj(proj='lcc', lat_1=38.5, lat_2=38.5, lat_0=38.5, lon_0=-97.5, R=6371229)
def at(M, z, lat, lon):
    """the forecast between its points: from the (up to four) points around a place, by distance; nothing farther than 45 km from every point"""
    from scipy.spatial import cKDTree; dist, k = cKDTree(np.c_[P_(M['lon'], M['lat'])]).query(np.c_[P_(lon, lat)], k=4); w = np.maximum(1 - dist / 55000, 0) ** 2 + 1e-9 * (dist < 45000); ok = dist[:, 0] < 45000; p = np.where(ok, 1 / (1 + np.exp(-(w * z[k]).sum(1) / np.maximum(w.sum(1), 1e-12))), 0); return p
def load(model):
    """the model file must match the SHA-256 recorded beside it when it was frozen, or it is not loaded"""
    if hashlib.sha256(open(model, 'rb').read()).hexdigest() != open(model + '.sha256').read().split()[0].lower(): raise SystemExit('the model file does not match its recorded SHA-256; not loading it')
    return joblib.load(model)
def main(day, model, cells, big, small):
    import h3; d = dtm.date.fromisoformat(day); y = d - dtm.timedelta(1); M = load(model); A = 'https://www.spc.noaa.gov/products/outlook/archive/'; d1 = outlook(get(f'{A}{d.year}/day1otlk_{d:%Y%m%d}_1200-shp.zip'), M['lat'], M['lon'])
    if d1 is None: raise SystemExit("SPC's 06 UTC outlook is not there yet")
    d2 = outlook(get(f'{A}{y.year}/day2otlk_{y:%Y%m%d}_1730-shp.zip'), M['lat'], M['lon']); z = forecast(M, d, d1, d2); R = list(csv.DictReader(open(cells))); p = at(M, z, np.array([float(r['lat']) for r in R]), np.array([float(r['lon']) for r in R])); os.makedirs(os.path.dirname(small) or '.', exist_ok=True)
    with open(small, 'w') as f: f.write('sid,p\n' + ''.join(f"{r['sid']},{v:.5f}\n" for r, v in zip(R, p)))
    H = sorted({h3.latlng_to_cell(a, b, 3) for a, b in zip(M['lat'], M['lon'])}); L = np.array([h3.cell_to_latlng(c) for c in H]); q = at(M, z, L[:, 0], L[:, 1])
    with open(big, 'w') as f: f.write('cell,p\n' + ''.join(f'{c},{v:.5f}\n' for c, v in zip(H, q)))
    print(f"tornado {day}: SPC's early outlook has {100 * d1[0].max():.0f}%, highest chance here {100 * p.max():.1f}%, cells with 2% or more {int((p >= .02).sum())}")
if __name__ == '__main__': main(*sys.argv[1:6])
