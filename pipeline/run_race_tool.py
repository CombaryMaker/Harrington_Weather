# Harrington Weather - runs a race fetch script (HRRR or station data) with the small patches from patch.py.
# Usage: python run_race_tool.py hrrr <cat> <Y0> <Y1>        fog/rain/snow HRRR 18 UTC inputs (env DAYS=YYYY-MM-DD,... for chosen days)
#        python run_race_tool.py fetch <cat> asos|mos         station reports / NOAA MOS (env Y0/Y1 for ASOS years, MOSY for MOS years)
#        python run_race_tool.py storm <script> <Y0> <Y1>     hail/wind HRRR 11 UTC inputs: hrrr_rt.py, hrrr_days.py or hrrr_fine.py
#                                                             (run inside <work>/hail; env DAYS for chosen days)
#        python run_race_tool.py five <pm|night|pm2|lag09|lag06>   HRRR inputs of the five newer forecasts (env DAYS for chosen days)
#        python run_race_tool.py grid <model.joblib>          writes the small grid file (feats12.npz) the hail/wind HRRR fetch
#                                                             reads, from the hail-prone area mask stored in a frozen model
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from patch import hrrr_day_text, fetch_text, storm_fetch_text
kind, cat = sys.argv[1], sys.argv[2]
if kind == 'five':
    from patch5 import hrrr_day_text as five_hrrr_text
    sys.argv = ['hrrr5.py', cat, '0', '1']
    exec(compile(five_hrrr_text(), 'race/five/hrrr5.py', 'exec'), {'__name__': '__main__'}); sys.exit()
if kind == 'grid':
    import hashlib, joblib, numpy as np
    want = open(cat + '.sha256').read().split()[0].lower()
    if hashlib.sha256(open(cat, 'rb').read()).hexdigest() != want: sys.exit(f'model file {cat} does not match its recorded SHA-256; not loading it')
    M = joblib.load(cat); yy, xx = np.nonzero(M['M'])
    np.savez('feats12.npz', yy=yy, xx=xx, lat=M['lat'], lon=M['lon']); print('grid file written:', len(yy), 'areas'); sys.exit()
code = storm_fetch_text(cat) if kind == 'storm' else hrrr_day_text(cat) if kind == 'hrrr' else fetch_text(cat)
sys.argv = [f'{kind}_{cat}.py'] + sys.argv[3:]
exec(compile(code, sys.argv[0], 'exec'), {'__name__': '__main__'})
