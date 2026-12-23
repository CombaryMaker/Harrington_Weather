# Harrington Weather - the climatology of a place. At a station: its own. At a small map cell (a work folder with near.npz): the
# distance-weighted average (of the logarithm) of its three nearest stations.
import os, numpy as np
def clim_at(CLIM, mon, si):
    if not os.path.exists('near.npz'): return CLIM[mon, si]
    z = np.load('near.npz'); return np.exp((np.log(CLIM[mon[0]][z['n']] + 1e-6) * z['w']).sum(1))[si]
