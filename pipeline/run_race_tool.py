# Harrington Weather - runs a race fetch script (HRRR or station data) with the small patches from patch.py.
# Usage: python run_race_tool.py hrrr <cat> <Y0> <Y1>        (env DAYS=YYYY-MM-DD,... to fetch chosen days only)
#        python run_race_tool.py fetch <cat> asos|mos         (env Y0/Y1 for ASOS years, MOSY for MOS years)
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from patch import hrrr_day_text, fetch_text
kind, cat = sys.argv[1], sys.argv[2]
code = hrrr_day_text(cat) if kind == 'hrrr' else fetch_text(cat)
sys.argv = [f'{kind}_{cat}.py'] + sys.argv[3:]
exec(compile(code, sys.argv[0], 'exec'), {'__name__': '__main__'})
