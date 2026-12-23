# Harrington Weather - fetches NOAA's inputs of the two- and three-day forecasts for chosen evenings, with the race's own scripts.
# Usage (inside a work folder with stations.csv, and hrrr_points.npz for day 2): python fetch_days.py 2|3 <YYYY-MM-DD of the evening> [more days]
import os, sys
from patch_days import ROOT
from patch import insert_before
lead, days = sys.argv[1], sys.argv[2:]
name = {'2': 'hrrr_day2.py', '3': 'gfs_day3.py'}[lead]
t = open(os.path.join(ROOT, 'race', 'days', name)).read()
if lead == '2':
    t = insert_before(t, 'for k, day in enumerate(days):', f'days = [dtm.date.fromisoformat(x) for x in {days!r}]   # Harrington Weather: chosen days')
    sys.argv = [name, '0', '1']
else: sys.argv = [name, '0', '1'] + days
exec(compile(t, f'race/days/{name}', 'exec'), {'__name__': '__main__'})
