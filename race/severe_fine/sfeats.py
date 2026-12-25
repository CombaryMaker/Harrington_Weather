# inputs of the severe hail and wind forecast. Usage: python3 sfeats.py -> sf_X.bin, sf.npz (rows: active days, points with any signal). Michael Hugh Harrington. Patent Pending.
import os, sys, time, datetime as dtm, numpy as np, warnings; warnings.filterwarnings('ignore'); t0 = time.time(); HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE + '/../torn')
from ideas import *; import hfeats; B['nado'] = B['d1_1630'] = B['d1_1300'] = None; os.chdir(HERE); S = {k: v for k, v in np.load('base.npz').items() if k[0] in 'hwrcyq' }
QUIET = np.maximum(np.nan_to_num(S['hail_d1_1200'][:, 0]).max(1), np.nan_to_num(S['wind_d1_1200'][:, 0]).max(1)) < .149
def clim(k):
    w = np.exp(-.5 * (np.arange(-45, 46) / 15) ** 2); w /= w.sum(); C = S['c_' + k]; o = np.stack([sum(w[a + 45] * C[(q + a) % 366] for a in range(-45, 46)) for q in range(366)]); return np.maximum(smooth(o / 23, 3.0), 2e-5)
KS = ('hail', 'sighail', 'wind', 'sigwind'); CLS = {k: clim(k) for k in KS}
def spc_part(a):
    """version B only: SPC's outlooks of 06 UTC and of the day before, hail and wind"""
    o = []
    for w in ('hail', 'wind'):
        g = grid(S[w + '_d1_1200'][a, 0]); h = grid(np.minimum(np.nan_to_num(S[w + '_d1_1200'][a, 1]), 2)); d2 = S[w + '_d2_1730'][a]; miss = np.isnan(d2[0, 0]); G2 = grid(d2[0]); H2 = grid(np.minimum(np.nan_to_num(d2[1]), 1))
        o += [g[jj, ii]] + [(gaussian_filter(g, s) / np.maximum(gaussian_filter(MASK, s), .05))[jj, ii] for s in (1, 2, 4)] + [h[jj, ii], gaussian_filter(h, 1)[jj, ii], gaussian_filter(h, 3)[jj, ii], np.full(n, g.max()), np.full(n, np.log1p((g >= .15).sum()))]
        o += [np.full(n, np.nan) if miss else x for x in (G2[jj, ii], gaussian_filter(G2, 2)[jj, ii], gaussian_filter(H2, 1)[jj, ii], np.full(n, G2.max()))]
        for k, m in zip(RING, RM): o.append((convolve(g, k, mode='constant') / m)[jj, ii] - g[jj, ii])
    return np.stack(o, 1).astype(np.float32)
def place(a): q = min(doy[a], 366) - 1; return np.stack([np.log(CLS[k][q]) for k in KS] + [B['lat'], B['lon'], np.full(n, np.cos(2 * np.pi * doy[a] / 365)), np.full(n, np.sin(2 * np.pi * doy[a] / 365))], 1).astype(np.float32)
def severe(a):
    """storm model: hail size and wind gusts of three runs hour by hour, layers, several area sizes, eight directions, line shape of the storms"""
    d = dtm.date.fromordinal(int(day[a])); z = np.load(f's40/{d:%Y%m%d}.npz'); u = z['u'].astype(np.float32); x = np.nan_to_num(z['e'].astype(np.float32)); h = np.load(f'../torn/h40/{d:%Y%m%d}.npz'); e = np.nan_to_num(h['e'].astype(np.float32)); uh = np.maximum(h['u'][:, :, 0].astype(np.float32) / 4, 0); o = []; add = lambda v: o.append(v[jj, ii]); G = lambda v, s: gaussian_filter(v, s) if s else v
    have = [k for k in range(3) if u[k].max() >= 0] or [0]; u = np.maximum(u, 0); H, W = u[:, :, 0], u[:, :, 1] / 10; cap = e[:, 0, 0]; sh = np.hypot(e[:, 5, 0], e[:, 6, 0]); t7, t5, d7, z0, pw = x[:, 0], x[:, 1], x[:, 2], x[:, 3], x[:, 4]; lr = np.where(t5 > 100, (t7 - t5) / 2.9, 0); dep7 = np.maximum(t7 - d7, 0); u7 = np.hypot(x[:, 5], x[:, 6]); u5 = np.hypot(x[:, 7], x[:, 8]); tc = e[:, 11, 0] - 273.15; tdd = np.maximum(e[:, 11, 0] - e[:, 10, 0], 0)
    ship = np.clip(cap, 0, 6000) * np.clip(lr, 4, 9.5) * np.clip(sh, 7, 27) * np.maximum(273.15 - t5, 5) / 8e6; dmg = np.clip(cap, 0, 6000) / 2000 * np.clip(tdd, 0, 25) / 10 * np.clip(u7, 0, 25) / 10
    for v in (ship, dmg): add(v.max(0)); add(G(v.max(0), 2)); [add(v[q]) for q in range(4)]
    for v in (lr, dep7, z0, pw, u7, u5, tdd, tc): add(v.max(0)); add(v.min(0))
    add(sh.max(0)); add(cap.max(0)); add(np.hypot(x[:, 7] - x[:, 5], x[:, 8] - x[:, 6]).max(0))
    for F, T in ((H, (15, 25, 40, 55)), (W, (15, 20, 25, 30))):
        M = F.max(1); add(M[2]); add(M[have].mean(0)); add(M[have].min(0)); add(G(M[have].mean(0), 1)); add(G(M[have].mean(0), 3))
        for thr in T:
            for s in (1, 2, 4): add(np.mean([G((M[k] >= thr).astype(np.float32), s) for k in have], 0))
        add(np.mean([(F[k] >= T[1]).sum(0) for k in have], 0).astype(np.float32)); A = np.log1p(M[have].mean(0))
        for k in KX: add(convolve(A, k) / k.sum() - A)
    act = (np.stack([np.minimum(np.nan_to_num(ship[min(max(int(round((hh - 18) / 3)), 0), 3)]), 5) for hh in range(15, 31)])); add(np.log1p((H[have] * act[None]).max(1).mean(0))); add(G(np.log1p((H[have] * act[None]).max(1).mean(0)), 2)); add(np.log1p((H[have] * np.log1p(uh[have])).max(1).mean(0))); add(G(np.log1p((W[have] * (H[have] > 5)).max(1).mean(0)), 1)); add(G(np.log1p((W[have] * (H[have] > 5)).max(1).mean(0)), 3)); add(np.log1p(uh[have].max(1).mean(0)))
    w = np.maximum(W[have].max(1).mean(0) - 13, 0) * (H[have].max(1).mean(0) > 5) + 1e-3; Yg, Xg = np.mgrid[0:81, 0:138].astype(np.float32)          # line shape: how stretched the gust area is (bow echoes, squall lines), and its direction against the wind aloft
    for s in (3, 6): g = lambda v: gaussian_filter(v, s); Q = g(w); mx, my = g(w * Xg) / Q, g(w * Yg) / Q; a_, b_, c_ = g(w * Xg ** 2) / Q - mx ** 2, g(w * Xg * Yg) / Q - mx * my, g(w * Yg ** 2) / Q - my ** 2; q = np.hypot(a_ - c_, 2 * b_); add(q / np.maximum(a_ + c_, .1)); add(np.log(Q)); th = .5 * np.arctan2(2 * b_, a_ - c_); add(np.abs(np.sin(th - np.arctan2(x[1, 6], x[1, 5]))))
    for v in (H, W): add(np.log1p((v[have].max(1).mean(0) >= (25, 20)[v is W]).sum()) * np.ones((81, 138), np.float32))
    add(H[have][:, 9:].max(1).mean(0)); add(W[have][:, 9:].max(1).mean(0)); add(W[have].argmax(1).mean(0).astype(np.float32)); return np.nan_to_num(np.stack(o, 1).astype(np.float32), nan=0, posinf=0, neginf=0)
if __name__ == '__main__':
    ids = np.array([a for a in np.nonzero(~QUIET & (yr >= 2019))[0] if os.path.exists(f's40/{dtm.date.fromordinal(int(day[a])):%Y%m%d}.npz')]); L = np.zeros((len(ids), n), bool); fo = open('sf_X.bin', 'wb'); nr = 0; print('active days', (~QUIET & (yr >= 2019)).sum(), 'with storm models', len(ids))
    for q, a in enumerate(ids):
        PL, V, C, I, P_ = place(a), severe(a), hrrr_feats(a), ideas(a), spc_part(a); l = (P_[:, 3] > .004) | (P_[:, 24] > .004) | (V[:, 0] > .3) | (C[:, hfeats.HN.index('capemax')] > 500); L[q] = l; x = np.concatenate([PL, V, C, I, P_], 1)[l]; nr += len(x); x.tofile(fo)
        if q % 200 == 0: print(q, x.shape, round(time.time() - t0), 's', flush=True)
    fo.close(); Yy = {k: np.load('base.npz')['y_' + k][ids] for k in KS}; print('rows', nr, 'columns', [v.shape[1] for v in (PL, V, C, I, P_)], 'share', L.mean(), 'events in rows', {k: round(float(v[L].sum() / v.sum()), 4) for k, v in Yy.items()}); np.savez('sf.npz', ids=ids, live=L, shape=(nr, x.shape[1]), parts=[v.shape[1] for v in (PL, V, C, I, P_)])
