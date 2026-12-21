# Harrington Weather - finds hail/wind HRRR day files with a one-off gap and removes them, so the fetch scripts
# (which skip days already on disk) download those days once more.
# The race fetch scripts keep going when a download fails, which can leave a piece empty for one day. A piece that is
# empty on a day but present on the day before or the day after is treated as a one-off gap. A piece that is empty on
# the neighbouring days too is a standing gap in NOAA's archive (for example forecast hours HRRR did not yet run) and is left.
# Usage (inside work/hail): python storm_gaps.py [remove]   -> prints the gap files; with "remove" also deletes them
import sys, glob, os
import numpy as np
remove = len(sys.argv) > 1 and sys.argv[1] == 'remove'
def pieces(kind, f):
    if kind == 'hrrr_rt':
        z = np.load(f, allow_pickle=False); return np.r_[np.isnan(z['cm']).all((1, 2)), np.isnan(z['fm'].astype(np.float32)).all((1, 2))]   # per snapshot hour
    a = np.load(f, allow_pickle=False)
    if kind == 'hrrr_cells': return np.isnan(a[:, :, 0, :]).all(2).ravel()      # per field and forecast hour
    return np.isnan(a[:, 0, :]).all(1)                                           # hrrr_fine: per field
found = []
for kind, ext in (('hrrr_rt', 'npz'), ('hrrr_cells', 'npy'), ('hrrr_fine', 'npy')):
    files = sorted(glob.glob(f'{kind}/*.{ext}')); miss = [pieces(kind, f) for f in files]
    for i, m in enumerate(miss):
        if not m.any(): continue
        standing = np.ones_like(m)
        if i > 0: standing &= miss[i - 1]
        if i + 1 < len(miss): standing &= miss[i + 1]
        if (m & ~standing).any(): found.append(files[i])
print(len(found), 'day files with a one-off gap:', ' '.join(found))
if remove:
    for f in found: os.remove(f)
