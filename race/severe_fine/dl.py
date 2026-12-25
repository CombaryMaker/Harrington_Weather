# HRRR hail size and 10 m wind, hourly maxima 15-06 UTC of the 00, 06 and 11 UTC runs (maximum in blocks of 39 km), and extra layers at 18, 21, 00, 03 UTC. Michael Hugh Harrington. Patent Pending. Measured model outputs only.   python3 dl.py K N -> s40/, h40/
import sys; K_, N_ = int(sys.argv[1]), int(sys.argv[2]); src = open('../torn/hrrr40e.py').read(); sys.argv = ['x', '0', '1', '2019-01-01', '2019-01-02']; exec(src.split('ex = ThreadPoolExecutor(14)')[0])
from pathlib import Path; H = Path('../torn/h40'); ex = ThreadPoolExecutor(14); os.makedirs('s40', exist_ok=True); t0 = time.time(); n = 0
SV = [('HAIL', 'entire atmosphere'), ('WIND', '10 m above')]; XT = [('TMP', '700 mb'), ('TMP', '500 mb'), ('DPT', '700 mb'), ('HGT', '0C isotherm'), ('PWAT', 'entire atm'), ('UGRD', '700 mb'), ('VGRD', '700 mb'), ('UGRD', '500 mb'), ('VGRD', '500 mb')]
D = [dtm.date.fromisoformat(x) for x in open('days.txt').read().split()][K_::N_]
for d in D:
    f, g = Path(f's40/{d:%Y%m%d}.npz'), H / f'{d:%Y%m%d}.npz'
    if f.exists() and g.exists(): continue
    new = not g.exists(); A = SV + (UH if new else []); E_ = XT + (ENV if new else []); Z = [(r, h) for r in (0, 6, 11) for h in range(15, 31) if h - r <= (18 if r == 11 else 36)]
    R = list(ex.map(lambda a: pick(url(d, *a), A, 'max'), Z)); u = np.full((3, 16, len(A), 81, 138), np.nan, np.float32)
    for (r, h), v in zip(Z, R):
        for q in range(len(A)):
            if v[q] is not None: u[(0, 6, 11).index(r), h - 15, q] = v[q]
    e = np.full((4, len(E_), 2, 81, 138), np.nan, np.float32)
    def env(j):
        h = (18, 21, 24, 27)[j]; v = pick(url(d, 11, h), E_, 'mean'); return pick(url(d, 6, h), E_, 'mean') if all(x is None for x in v) else v
    for j, v in enumerate(ex.map(env, range(4))):
        for q in range(len(E_)):
            if v[q] is not None: e[j, q] = v[q]
    w = u[:, :, :2].copy(); w[:, :, 0] *= 1000; w[:, :, 1] *= 10          # hail mm, wind 0.1 m/s
    np.savez_compressed(str(f) + '.t.npz', u=np.round(np.nan_to_num(w, nan=-1)).clip(-1, 32000).astype(np.int16), e=e[:, :9, 0].astype(np.float16)); os.replace(str(f) + '.t.npz', f)
    if new: np.savez_compressed(str(g) + '.t.npz', u=np.round(np.nan_to_num(u[:, :, 2:], nan=-1) * 4).clip(-4, 32000).astype(np.int16), e=e[:, 9:].astype(np.float16)); os.replace(str(g) + '.t.npz', g)
    n += 1
    if n % 20 == 1: print(d, n, 'of', len(D), 'hail max mm', np.nanmax(w[:, :, 0]), 'wind max', np.nanmax(w[:, :, 1]) / 10, round(time.time() - t0), 's', flush=True)
print('done', flush=True)
