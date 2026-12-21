# Harrington Weather - finds HRRR day files with a one-off gap, so those days can be fetched once more before training.
# The race HRRR fetch keeps going when a download fails, which can leave a field empty for one day. A field that is
# empty on a day but present on the day before or the day after is treated as a one-off gap. A field that is empty on
# both neighbouring days as well is a standing gap in NOAA's archive (for example hours HRRR did not yet run) and is left.
# Usage (inside the work folder): python hrrr_gaps.py <cat>   -> prints the days as YYYY-MM-DD, space separated
import sys, glob, os
import numpy as np
cat = sys.argv[1]
miss = {os.path.basename(f)[:8]: np.isnan(np.load(f, allow_pickle=False)).all(0) for f in sorted(glob.glob(f'hrrr_{cat}/*.npy'))}
days = sorted(miss); out = []
for i, d in enumerate(days):
    m = miss[d]
    if not m.any(): continue
    standing = np.ones_like(m)
    if i > 0: standing &= miss[days[i - 1]]
    if i + 1 < len(days): standing &= miss[days[i + 1]]
    if (m & ~standing).any(): out.append(f'{d[:4]}-{d[4:6]}-{d[6:]}')
print(' '.join(out))
