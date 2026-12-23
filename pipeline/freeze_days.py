# Harrington Weather - trains a two- or three-day race model as raced and saves it frozen (run once, by hand).
# Design: Michael Hugh Harrington. Patent Pending. Usage, inside a folder laid out as race/days/HOW-TO-RUN.txt says:
#   python freeze_days.py snow2|rain2|snow3|rain3 <out.joblib>
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from patch_days import freeze_text, SETS
key, out = sys.argv[1], os.path.abspath(sys.argv[2])
sizes = f'saved/{SETS[key][0]}_day{SETS[key][1]}_sizes.npz'
if os.path.exists(sizes): sys.exit(f'{sizes} is there: move it away, a freeze must train')
exec(compile(freeze_text(key), f'race/days/{key} (freeze)', 'exec'), {'__name__': '__main__', 'KEY': key, 'LEAD': SETS[key][1], 'OUT': out})
