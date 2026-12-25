# version L: features without Nadocast. Usage: python3 live1.py -> fl.npz (rows: active days, points where the surroundings have any signal)
from ideas import *; import os, time; t0 = time.time()
D1 = np.nan_to_num(B['d1_1200'][:, 0]); act = (D1.max(1) > 0) & (yr >= 2019); have = np.array([os.path.exists(f'h40/{dtm.date.fromordinal(int(d)):%Y%m%d}.npz') for d in day]); use = act & have; ids = np.nonzero(use)[0]; print('active', act.sum(), 'with storm models', use.sum())
SE = smooth(D1, 1.0); fr = {}
def far(a):
    """SPC's early outlooks at several sizes and in eight directions; place and season"""
    g = grid(D1[a]); h = grid(np.minimum(np.nan_to_num(B['d1_1200'][a, 1]), 2)); d2 = B['d2_1730'][a]; miss = np.isnan(d2[0, 0]); G2 = grid(d2[0]); o = [g[jj, ii]] + [(gaussian_filter(g, s) / np.maximum(gaussian_filter(MASK, s), .05))[jj, ii] for s in (1, 2, 4)] + [h[jj, ii], gaussian_filter(h, 1)[jj, ii], maximum_filter(g, 9)[jj, ii], np.full(n, g.max()), np.full(n, np.log1p((g >= .05).sum()))]
    o += [np.full(n, np.nan) if miss else x for x in (G2[jj, ii], gaussian_filter(G2, 2)[jj, ii], np.full(n, G2.max()))]; c = g[jj, ii]
    for k, m in zip(RING, RM): o.append((convolve(g, k, mode='constant') / m)[jj, ii] - c)
    o += [np.log(CLIM[a]), B['lat'], B['lon'], np.full(n, np.cos(2 * np.pi * doy[a] / 365)), np.full(n, np.sin(2 * np.pi * doy[a] / 365))]; return np.stack(o, 1).astype(np.float32)
if __name__ == '__main__':
    X, L = [], np.zeros((len(ids), n), bool); fo = open('fl_X.bin', 'wb'); nr = 0
    for q, a in enumerate(ids):
        H = hrrr_feats(a); I = ideas(a); F = far(a); import hfeats; HN = hfeats.HN; k1, k2, k3 = HN.index('uh25_p25_s4'), HN.index('stpmax_s3'), HN.index('uh03_p15_s4'); l = (F[:, 3] > .002) | (H[:, k1] > .02) | (H[:, k2] > .15) | (H[:, k3] > .02); L[q] = l; x = np.concatenate([F, H, I], 1)[l]; nr += len(x); nc = x.shape[1]; x.tofile(fo)
        if q % 300 == 0: print(q, round(time.time() - t0), 's', flush=True)
    fo.close(); print('rows', nr, nc, 'share live', L.mean(), 'events on active days', Y[ids].sum(), 'outside the rows', Y[ids][~L].sum()); np.savez('fl.npz', ids=ids, live=L, shape=(nr, nc))
