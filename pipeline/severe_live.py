# Harrington Weather - today's hail and severe wind forecast on the small cells: chance of a report within 25 miles, 12 UTC to 12 UTC: hail of 1 inch or more, hail of 2 inches or more, severe thunderstorm wind.
# Michael Hugh Harrington. Patent Pending. Measured model outputs only. Version B of race/severe_fine (rules 7-10): NOAA's HRRR runs of 00, 06 and 11 UTC, SPC's EARLY outlooks (06 UTC today, Day 2 of yesterday)
# as an input, place, season, and NOAA's El Nino and Madden-Julian figures of at least 8 days before. The input calculations are those of race/severe_fine/sfeats.py, checked number by number (race_results/severe_fine/REPLAY-app-code.txt).
# Usage: python severe_live.py <day> <models/severe.joblib> <race/cells/stations.csv> <out folder>     writes hail_, wind_ (large cells) and fine/hail_, fine/wind_, fine/sighail_ <day>.csv, all or nothing
import csv, os, sys, datetime as dtm, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import torn_live as T; from torn_live import RING, logit, gaussian_filter, convolve; from plain_trees import raw
from concurrent.futures import ThreadPoolExecutor
SV = [('HAIL', 'entire atmosphere'), ('WIND', '10 m above')]; XT = [('TMP', '700 mb'), ('TMP', '500 mb'), ('DPT', '700 mb'), ('HGT', '0C isotherm'), ('PWAT', 'entire atm'), ('UGRD', '700 mb'), ('VGRD', '700 mb'), ('UGRD', '500 mb'), ('VGRD', '500 mb')]
def storm_model(d):
    """hourly hail size, 10 m wind and rotation of three runs, and the layers at 18, 21, 00 and 03 UTC -> (hail and wind, extra layers, rotation, layers)"""
    url = lambda run, vh: f'https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{d:%Y%m%d}/conus/hrrr.t{run:02d}z.wrfsfcf{vh - run:02d}.grib2'
    A, E = SV + T.UH, XT + T.ENV; Z = [(r, h) for r in (0, 6, 11) for h in range(15, 31) if h - r <= (18 if r == 11 else 36)]; u = np.full((3, 16, 4, 81, 138), np.nan, np.float32); e = np.full((4, len(E), 2, 81, 138), np.nan, np.float32)
    def env(j): h = (18, 21, 24, 27)[j]; v = T.pick(url(11, h), E, 'mean'); return T.pick(url(6, h), E, 'mean') if all(x is None for x in v) else v
    with ThreadPoolExecutor(8) as ex:
        for (r, h), v in zip(Z, ex.map(lambda a: T.pick(url(*a), A, 'max'), Z)):
            for q in range(4):
                if v[q] is not None: u[(0, 6, 11).index(r), h - 15, q] = v[q]
        for j, v in enumerate(ex.map(env, range(4))):
            for q in range(len(E)):
                if v[q] is not None: e[j, q] = v[q]
    if np.isnan(u[2, :15, :3]).any() or np.isnan(e[:, [0, 1, 9]][:, :, 0]).any() or np.isnan(u[:2, :, 0]).all((1, 2, 3)).any(): raise SystemExit('NOAA HRRR runs not complete')
    w = u[:, :, :2].copy(); w[:, :, 0] *= 1000; w[:, :, 1] *= 10
    return np.round(np.nan_to_num(w, nan=-1)).clip(-1, 32000).astype(np.int16), e[:, :9, 0].astype(np.float16), np.round(np.nan_to_num(u[:, :, 2:], nan=-1) * 4).clip(-4, 32000).astype(np.int16), e[:, 9:].astype(np.float16)
def signals(d, wk, romi):
    """El Nino sea temperatures and the Madden-Julian figures as known 8 days before"""
    M_ = {m: i + 1 for i, m in enumerate('JAN FEB MAR APR MAY JUN JUL AUG SEP OCT NOV DEC'.split())}; w = {}; r = {}
    for l in wk.splitlines():
        a = l[:10].strip()
        if len(a) == 9 and a[2:5] in M_: v = l[10:].replace('-', ' -').split(); w[dtm.date(int(a[5:]), M_[a[2:5]], int(a[:2])).toordinal()] = [float(v[q]) for q in (1, 3, 5, 7)]
    for l in romi.splitlines():
        a = l.split()
        try: r[dtm.date(int(a[0]), int(a[1]), int(a[2])).toordinal()] = (float(a[4]), float(a[5]))
        except Exception: pass
    k = np.array(sorted(w)); i = np.searchsorted(k, d.toordinal() - 8) - 1; q = next((r[d.toordinal() - g] for g in range(8, 30) if d.toordinal() - g in r), (np.nan, np.nan)); return [*w[k[i]], *q, np.hypot(*q)]
class Day(T.Day):
    def __init__(s, M, d, O):
        super().__init__({**M, 'clim': M['clim'][0]}, d, None, None, None, None); s.O = O; s.M = M; q = min(s.doy, 366) - 1; s.lcs = {k: M['clim'][i][q] for i, k in enumerate(M['order'])}
        s.quiet = max(O['hail'][0][0].max(), O['wind'][0][0].max()) < .149
    def place(s): return np.stack([s.lcs[k] for k in s.M['order']] + [s.lat, s.lon, np.full(s.n, np.cos(2 * np.pi * s.doy / 365)), np.full(s.n, np.sin(2 * np.pi * s.doy / 365))], 1).astype(np.float32)
    def spc(s):
        """SPC's outlooks of 06 UTC and of the day before, hail and wind"""
        o = []; jj, ii, n, K = s.jj, s.ii, s.n, s.mask
        for w in ('hail', 'wind'):
            d1, d2 = s.O[w]; g = s.grid(d1[0]); h = s.grid(np.minimum(d1[1], 2)); miss = d2 is None; G2 = s.grid(np.zeros(n) if miss else d2[0]); H2 = s.grid(np.zeros(n) if miss else np.minimum(d2[1], 1))
            o += [g[jj, ii]] + [(gaussian_filter(g, k) / np.maximum(gaussian_filter(K, k), .05))[jj, ii] for k in (1, 2, 4)] + [h[jj, ii], gaussian_filter(h, 1)[jj, ii], gaussian_filter(h, 3)[jj, ii], np.full(n, g.max()), np.full(n, np.log1p((g >= .15).sum()))]
            o += [np.full(n, np.nan) if miss else x for x in (G2[jj, ii], gaussian_filter(G2, 2)[jj, ii], gaussian_filter(H2, 1)[jj, ii], np.full(n, G2.max()))]
            for k in RING: o.append((convolve(g, k, mode='constant') / np.maximum(convolve(K, k, mode='constant'), 1))[jj, ii] - g[jj, ii])
        return np.stack(o, 1).astype(np.float32)
    def severe(s, su, sx):
        """hail size and gusts of three runs hour by hour, layers, several area sizes, eight directions, line shape of the storms"""
        u = su.astype(np.float32); x = np.nan_to_num(sx.astype(np.float32)); e = np.nan_to_num(s.e.astype(np.float32)); uh = np.maximum(s.u[:, :, 0].astype(np.float32) / 4, 0); o = []; add = lambda v: o.append(v[s.jj, s.ii]); G = lambda v, k: gaussian_filter(v, k) if k else v
        have = [k for k in range(3) if u[k].max() >= 0] or [0]; u = np.maximum(u, 0); H, W = u[:, :, 0], u[:, :, 1] / 10; cap = e[:, 0, 0]; sh = np.hypot(e[:, 5, 0], e[:, 6, 0]); t7, t5, d7, z0, pw = x[:, 0], x[:, 1], x[:, 2], x[:, 3], x[:, 4]; lr = np.where(t5 > 100, (t7 - t5) / 2.9, 0); dep7 = np.maximum(t7 - d7, 0); u7 = np.hypot(x[:, 5], x[:, 6]); u5 = np.hypot(x[:, 7], x[:, 8]); tc = e[:, 11, 0] - 273.15; tdd = np.maximum(e[:, 11, 0] - e[:, 10, 0], 0)
        ship = np.clip(cap, 0, 6000) * np.clip(lr, 4, 9.5) * np.clip(sh, 7, 27) * np.maximum(273.15 - t5, 5) / 8e6; dmg = np.clip(cap, 0, 6000) / 2000 * np.clip(tdd, 0, 25) / 10 * np.clip(u7, 0, 25) / 10
        for v in (ship, dmg): add(v.max(0)); add(G(v.max(0), 2)); [add(v[q]) for q in range(4)]
        for v in (lr, dep7, z0, pw, u7, u5, tdd, tc): add(v.max(0)); add(v.min(0))
        add(sh.max(0)); add(cap.max(0)); add(np.hypot(x[:, 7] - x[:, 5], x[:, 8] - x[:, 6]).max(0))
        for F, thr_ in ((H, (15, 25, 40, 55)), (W, (15, 20, 25, 30))):
            M = F.max(1); add(M[2]); add(M[have].mean(0)); add(M[have].min(0)); add(G(M[have].mean(0), 1)); add(G(M[have].mean(0), 3))
            for thr in thr_:
                for q in (1, 2, 4): add(np.mean([G((M[k] >= thr).astype(np.float32), q) for k in have], 0))
            add(np.mean([(F[k] >= thr_[1]).sum(0) for k in have], 0).astype(np.float32)); A = np.log1p(M[have].mean(0))
            for k in RING: add(convolve(A, k) / k.sum() - A)
        act = np.stack([np.minimum(np.nan_to_num(ship[min(max(int(round((hh - 18) / 3)), 0), 3)]), 5) for hh in range(15, 31)]); add(np.log1p((H[have] * act[None]).max(1).mean(0))); add(G(np.log1p((H[have] * act[None]).max(1).mean(0)), 2)); add(np.log1p((H[have] * np.log1p(uh[have])).max(1).mean(0))); add(G(np.log1p((W[have] * (H[have] > 5)).max(1).mean(0)), 1)); add(G(np.log1p((W[have] * (H[have] > 5)).max(1).mean(0)), 3)); add(np.log1p(uh[have].max(1).mean(0)))
        w = np.maximum(W[have].max(1).mean(0) - 13, 0) * (H[have].max(1).mean(0) > 5) + 1e-3; Yg, Xg = np.mgrid[0:81, 0:138].astype(np.float32)
        for k in (3, 6): g = lambda v: gaussian_filter(v, k); Q = g(w); mx, my = g(w * Xg) / Q, g(w * Yg) / Q; a_, b_, c_ = g(w * Xg ** 2) / Q - mx ** 2, g(w * Xg * Yg) / Q - mx * my, g(w * Yg ** 2) / Q - my ** 2; q = np.hypot(a_ - c_, 2 * b_); add(q / np.maximum(a_ + c_, .1)); add(np.log(Q)); th = .5 * np.arctan2(2 * b_, a_ - c_); add(np.abs(np.sin(th - np.arctan2(x[1, 6], x[1, 5]))))
        for v in (H, W): add(np.log1p((v[have].max(1).mean(0) >= (25, 20)[v is W]).sum()) * np.ones((81, 138), np.float32))
        add(H[have][:, 9:].max(1).mean(0)); add(W[have][:, 9:].max(1).mean(0)); add(W[have].argmax(1).mean(0).astype(np.float32)); return np.nan_to_num(np.stack(o, 1).astype(np.float32), nan=0, posinf=0, neginf=0)
    def begin(s, k, L):
        """SPC's early outlook, smoothed and re-tuned: the forecast itself on quiet days"""
        d1 = s.O['hail' if 'hail' in k else 'wind'][0]; g = s.smooth(d1[0], 1.); h = s.smooth(np.minimum(d1[1], 1), 1.); X = np.column_stack([logit(np.maximum(g, .001)), g, h, s.lcs[k], np.full(s.n, float(s.quiet))]); return (X - L['mean']) / L['std'] @ L['coef'] + L['b']
def forecast(M, d, O, model=storm_model, sig=None, inputs=False):
    """log-odds at every point for each question; O: {'hail': (06 UTC outlook, Day 2 outlook or None), 'wind': ...}"""
    s = Day(M, d, O); Z = {k: s.begin(k, m['start']) for k, m in M['models'].items()}; X = l = None
    if not s.quiet:
        su, sx, s.u, s.e = model(d); V, C, I, P = s.severe(su, sx), s.rotation(), s.ideas(), s.spc(); I[:, 32:39] = np.array(sig if sig is not None else signals(d, M['wk'], M['romi']), np.float32)
        l = (P[:, 3] > .004) | (P[:, 24] > .004) | (V[:, 0] > .3) | (C[:, s.names.index('capemax')] > 500); X = np.concatenate([s.place(), V, C, I, P], 1)[l]; B = np.stack([np.where(np.isnan(X[:, c]), 0, 1 + np.searchsorted(E, X[:, c], side='right')) for c, E in enumerate(M['edges'])], 1)
        for k, m in M['models'].items(): z = Z[k].copy(); z[l] += np.mean([raw(t, B) for t in m['trees']], 0); Z[k] = z
        Z['sighail'] = np.minimum(Z['sighail'], Z['hail'])                       # two-inch hail is never more likely than one-inch hail
    return (Z, X, l) if inputs else Z
def text(u, old, least):
    """the newest file of NOAA; the one kept with the model if it cannot be had"""
    b = T.get(u); t = b.decode('ascii', 'replace') if b else ''; return t if len(t) >= least else old
def main(day, model, cells, out):
    import h3; d = dtm.date.fromisoformat(day); y = d - dtm.timedelta(1); M = T.load(model); A = 'https://www.spc.noaa.gov/products/outlook/archive/'; b1, b2 = T.get(f'{A}{d.year}/day1otlk_{d:%Y%m%d}_1200-shp.zip'), T.get(f'{A}{y.year}/day2otlk_{y:%Y%m%d}_1730-shp.zip')
    O = {w: (T.outlook(b1, M['lat'], M['lon'], w), T.outlook(b2, M['lat'], M['lon'], w)) for w in ('hail', 'wind')}
    if any(v[0] is None for v in O.values()): raise SystemExit("SPC's 06 UTC outlook is not there yet")
    M['wk'] = text('https://www.cpc.ncep.noaa.gov/data/indices/wksst9120.for', M['wk'], len(M['wk'])); M['romi'] = text('https://psl.noaa.gov/mjo/mjoindex/romi.cpcolr.1x.txt', M['romi'], len(M['romi'])); Z = forecast(M, d, O)
    R = list(csv.DictReader(open(cells))); la, lo = np.array([float(r['lat']) for r in R]), np.array([float(r['lon']) for r in R]); H = sorted({h3.latlng_to_cell(a, b, 3) for a, b in zip(M['lat'], M['lon'])}); L = np.array([h3.cell_to_latlng(c) for c in H]); W = {}; os.makedirs(os.path.join(out, 'fine'), exist_ok=True)
    for k, z in Z.items():
        p = T.at(M, z, la, lo); W[f'fine/{k}_{day}.csv'] = 'sid,p\n' + ''.join(f"{r['sid']},{v:.5f}\n" for r, v in zip(R, p)); print(f'{k} {day}: highest chance {100 * p.max():.1f}%, cells with 5% or more {int((p >= .05).sum())}')
        if k != 'sighail': W[f'{k}_{day}.csv'] = 'cell,p\n' + ''.join(f'{c},{v:.5f}\n' for c, v in zip(H, T.at(M, z, L[:, 0], L[:, 1])))
    for f, t in W.items(): open(os.path.join(out, f), 'w').write(t)
if __name__ == '__main__': main(*sys.argv[1:5])
