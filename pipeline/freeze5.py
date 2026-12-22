# Harrington Weather - trains one of the five newer station races once, exactly as raced, and saves its models frozen.
# Design: Michael Hugh Harrington (Sets, cascades, multi-line, multi-size Complexity). Patent Pending.
# Usage: python freeze5.py <thunder|humid|cold|ice> <out.joblib>
#   run inside a work folder holding the race's inputs: stations.csv, truth.npz, mos_pm.npz / mos_night.npz,
#   hrrr_pm/ or hrrr_night/ with their layout files (made by race/five/fetch5.py, prep5.py and hrrr5.py)
# The run also writes the race's own score table again (<cat>_freeze_rt.csv), to set against the race's.
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from patch5 import train_text, RACES, FIVE
sys.path.insert(0, FIVE)                          # wxcalc.py (heat index and wind chill), as the race imports it
cat, out = sys.argv[1], os.path.abspath(sys.argv[2])
os.environ['TAG'] = f'{cat}_freeze'; os.environ.pop('RESUME', None)
code = train_text(cat, out)
sys.argv = [RACES[cat][0], RACES[cat][1]]
exec(compile(code, f'race/five/{RACES[cat][0]} (freeze)', 'exec'), {'__name__': '__main__'})
