# U.S. snow: the same race with ECMWF's own temperature forecast added to ECMWF's re-tuning (its best shot). Ours unchanged.
import re, numpy as np
s = open('world_score.py').read(); s = s[:s.index("hA = gb(Xall, 'hA')")]; import sys
for k in range(1, 6):
    sys.argv = ['x', 'snow', str(k)]; g = {}; exec(s, g); y, yr, clim, E = g['y'], g['yr'], g['clim'], g['E1']; w = np.load(f'scores/snow_{k}.npz'); tc = np.nan_to_num(E[:, 12] - 273.15); X = np.column_stack([g['EX'], tc, np.abs(tc), np.maximum(tc, 0) * g['L'](E[:, 2])]); p, a = g['yearly'](X, 't'); o = w['best']; d = g['date']; np.savez(f'scores/snow_{k}_ect.npz', date=d, si=g['si'], ec=p)
    rng = np.random.default_rng(0)
    for nm, T in (('2022-2024', (yr >= 2022) & (yr <= 2024)), ('2025', yr == 2025)):
        T = T & ~np.isnan(o); u, inv = np.unique(d[T], return_inverse=True); e = np.bincount(inv, (p[T] - y[T]) ** 2 - (o[T] - y[T]) ** 2); r = [(e * np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))).sum() > 0 for _ in range(2000)]
        print(f"snow {k} {nm}: ECMWF with its temperature {g['bs'](p, T):.3f} rank {g['roc_auc_score'](y[T], p[T]):.4f} warn {g['csi'](a[T], y[T]):.3f} | ours {g['bs'](o, T):.3f} rank {g['roc_auc_score'](y[T], o[T]):.4f} | ahead in {100 * np.mean(r):.1f}%", flush=True)
