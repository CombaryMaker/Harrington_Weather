# Harrington Weather - trains the heat forecast (version 2 of the heat race) once, exactly as raced, and saves it frozen.
# Design: Michael Hugh Harrington (Sets, cascades, multi-line, multi-size Complexity). Patent Pending.
# Usage: python freeze_heat.py <out.joblib>
#   run inside a work folder holding the race's inputs: stations.csv, truth.npz, mos_pm.npz, morning.npz, heat_sizes.npz,
#   hrrr_pm/, hrrr_pm2/, hrrr_lag09/, hrrr_lag06/ with their layout files
# The race script race/five/heat2.py is run in its three steps (lines, eval, final), unedited apart from the recording
# hooks. "eval" chooses the design on the settings years again; the frozen model is the chosen design.
import sys, os, gc, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from patch5 import heat_train_text, FIVE
sys.path.insert(0, FIVE)
import numpy as np, joblib, sklearn
out = os.path.abspath(sys.argv[1]); os.environ['TAG'] = 'heat_freeze'
code = compile(heat_train_text(), 'race/five/heat2.py (freeze)', 'exec'); rec = {}; g = None
for mode in ('lines', 'eval', 'final'):
    del g; gc.collect()
    sys.argv = ['heat2.py', mode]; g = {'__name__': '__main__'}
    try: exec(code, g)
    except SystemExit: pass
    rec[mode] = g['_REC']; print('step', mode, 'done: models recorded', len(rec[mode]['oof']), 'Sets cascades', len(rec[mode]['sets']), flush=True)
choice = json.load(open('heat_freeze_choice.json'))['chosen']
assert choice.startswith('C'), 'the design chosen on the settings years is not the raced one: ' + choice
assert len(rec['lines']['oof']) == 40 and len(rec['eval']['oof']) == 13 and len(rec['eval']['sets']) == 37 and len(rec['final']['lfit']) >= 1
# the chosen design C is built last in "eval": its 4 size stacks and the second-turn model, and its 12 + 1 Sets cascades
d = g; rows25 = d['yr'] == 2025
joblib.dump({'cat': 'heat', 'oof': rec['lines']['oof'] + rec['eval']['oof'][-5:], 'sets': rec['eval']['sets'][-13:], 'ours': rec['final']['lfit'][0],
             'CLIM': d['CLIM'], 'design': choice, 'sklearn': sklearn.__version__,
             'layout': {k: [list(x) for x in json.load(open(f'hrrr_{k}_layout.json'))] for k in ('pm', 'pm2', 'lag09', 'lag06')},
             'check': {'day': np.array([str(d['days'][i]) for i in d['di'][d['fin']]]), 'sid': d['si'][d['fin']], 'p': d['p_ours'][d['fin']]},
             'rows2025': {'day': np.array([str(d['days'][i]) for i in d['di'][rows25]]), 'sid': d['si'][rows25]}},
            out, compress=3)
print('frozen model saved', out, '| design:', choice)
