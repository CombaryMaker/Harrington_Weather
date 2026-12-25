from tl import *
import warnings; warnings.filterwarnings('ignore')
from scipy.ndimage import maximum_filter, convolve
def grid(v): g = np.zeros((81, 138), np.float32); g[jj, ii] = np.nan_to_num(v); return g
yy, xx = np.mgrid[-10:11, -10:11]; r = np.hypot(yy, xx); az = (np.round(np.degrees(np.arctan2(xx, yy)) / 45).astype(int)) % 8; RING = [((r > a) & (r <= b) & (az == q)).astype(np.float32) for a, b in ((1.5, 4), (4, 9)) for q in range(8)]     # superregions: 60-160 and 160-350 km, eight directions
RM = [np.maximum(convolve(MASK, k, mode='constant'), 1) for k in RING]
def nado_feats(ids):
    F = []
    for a in ids:
        o = []; g = [grid(B['nado'][a, q] / 100) for q in (1, 3, 4, 5, 0)]
        for v in g: o.append(logit(v)[jj, ii])
        for v in g[:4]:
            for s in (1, 2, 4): o.append(logit(gaussian_filter(v, s) / np.maximum(gaussian_filter(MASK, s), .05))[jj, ii])
        o.append(logit(maximum_filter(g[0], 5))[jj, ii]); L0 = logit(g[0]) * MASK; c0 = L0[jj, ii]
        for k, m in zip(RING, RM): o.append((convolve(L0, k, mode='constant') / m)[jj, ii] - c0)
        t = g[0][jj, ii]; o += [np.full(n, logit(t.max())), np.full(n, np.log(t.sum() + 1e-3)), np.argsort(np.argsort(-t)).astype(np.float32), np.full(n, np.log(g[1].sum() + 1e-3)), np.full(n, logit(g[2].max()))]
        o += [np.log(CLIM[a]), B['lat'], B['lon'], np.full(n, np.cos(2 * np.pi * doy[a] / 365)), np.full(n, np.sin(2 * np.pi * doy[a] / 365))]; F.append(np.stack(o, 1).astype(np.float32))
    return F
def spc_feats(ids):
    F = []
    for a in ids:
        o = []
        for k in ('d1_1200', 'd2_1730'):
            v = B[k][a]; miss = np.isnan(v[0, 0]); g = grid(v[0]); h = grid(np.minimum(np.nan_to_num(v[1]), 1)); o += [np.full(n, np.nan) if miss else x for x in (g[jj, ii], gaussian_filter(g, 1)[jj, ii], gaussian_filter(g, 3)[jj, ii], h[jj, ii], np.full(n, g.max()))]
        F.append(np.stack(o, 1).astype(np.float32))
    return F
