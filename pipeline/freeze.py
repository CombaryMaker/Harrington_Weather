# Harrington Weather - trains a race model once on its learn/settings years and saves it frozen.
# Design: Michael Hugh Harrington (Sets, cascades, multi-line, multi-size Complexity). Patent Pending.
# Usage (inside a work folder holding stations.csv, asos/, mos/, hrrr_<cat>/):  python freeze.py <cat> <out.joblib>
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from patch import train_text
cat, out = sys.argv[1], os.path.abspath(sys.argv[2])
code = train_text(cat, out)
exec(compile(code, f'race/{cat}/{cat}_rt.py (freeze)', 'exec'), {'__name__': '__main__'})
