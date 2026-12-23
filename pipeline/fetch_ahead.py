# Harrington Weather - fetches everything a one- to five-day forecast for the evening of date D needs, into the current folder:
# its own weather-model run and the runs behind our earlier forecasts for the same evening (one and two days before).
# For 1 day the HRRR run of the day itself is fetched by run_race_tool.py; here come the runs behind our two- and three-day forecasts.
# Usage: python fetch_ahead.py <1|2|3|4|5> <YYYY-MM-DD of the evening>
import os, subprocess, sys, datetime as dtm
H = os.path.dirname(os.path.abspath(__file__)); lead, D = int(sys.argv[1]), dtm.date.fromisoformat(sys.argv[2])
for j in range(max(lead, 2), min(lead + 2, 6) + 1):
    if j < 4: cmd = [os.path.join(H, 'fetch_days.py'), str(j), str(D)]
    else: cmd = [os.path.join(H, '..', 'race', 'days', 'gfs_long.py'), '0', '1', str(D - dtm.timedelta(days=j - 1))]
    r = subprocess.run([sys.executable] + cmd, capture_output=True, text=True, env={**os.environ, 'LEADS': str(j)}); print((r.stdout.strip().split('\n') or [''])[-1])
    if r.returncode: sys.exit(r.stderr[-800:])
