# Harrington Weather - trains a race model once on its learn/settings years and saves it frozen.
# Design: Michael Hugh Harrington (Sets, cascades, multi-line, multi-size Complexity). Patent Pending.
# Usage: python freeze.py <cat> <out.joblib>
#   fog, rain, snow: run inside a work folder holding stations.csv, asos/, mos/, hrrr_<cat>/
#   hail, wind:      run inside <work>/hail or <work>/wind (inputs as laid out by storm_spc.sh and the storm_inputs job)
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from patch import train_text, storm_train_text, STORM
cat, out = sys.argv[1], os.path.abspath(sys.argv[2])
code = storm_train_text(cat, out) if cat in STORM else train_text(cat, out)
exec(compile(code, f'race/{cat} (freeze)', 'exec'), {'__name__': '__main__'})
