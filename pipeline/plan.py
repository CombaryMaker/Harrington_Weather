# Harrington Weather - decides which Harrington forecasts to compute now. Prints one line per forecast: "<category> <day>".
# A forecast is computed when its frozen model exists, NOAA's HRRR run for it is out, its forecast window has not ended,
# and it is not already published.
#   hail, wind:       HRRR 11 UTC run (last storm-forecast hour posted about 12:30 UTC) -> the day's 12 UTC to 12 UTC window
#   fog, rain, snow:  HRRR 18 UTC run (complete about 19:30 UTC) -> tonight's windows; snow only October to April, as raced
#   cold, freezing rain (ice):       HRRR 18 UTC run -> tonight's windows; October to April, as raced
#   thunderstorms, heat, humidity:   HRRR 12 UTC run (complete about 13:15 UTC) -> this afternoon; May to September, as raced
# Usage: python plan.py <published data folder> [models folder]
import sys, os, json, datetime as dtm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_hexes import WINDOWS, window
READY = {'hail': dtm.time(12, 40), 'wind': dtm.time(12, 40), 'fog': dtm.time(19, 40), 'rain': dtm.time(19, 40), 'snow': dtm.time(19, 40),
         'cold': dtm.time(19, 40), 'ice': dtm.time(19, 40), 'thunder': dtm.time(13, 25), 'heat': dtm.time(13, 25), 'humid': dtm.time(13, 25)}
COLD_MONTHS = (10, 11, 12, 1, 2, 3, 4); WARM_MONTHS = (5, 6, 7, 8, 9)      # each forecast runs only in the months it was raced in
SEASON = {'snow': COLD_MONTHS, 'cold': COLD_MONTHS, 'ice': COLD_MONTHS, 'thunder': WARM_MONTHS, 'heat': WARM_MONTHS, 'humid': WARM_MONTHS}
def plan(now, published, have_model):
    out = []
    for cat in WINDOWS:
        if not have_model(cat): continue
        day = now.date() if now.time() >= READY[cat] else now.date() - dtm.timedelta(days=1)
        if cat in SEASON and day.month not in SEASON[cat]: continue
        w = window(cat, day)
        if now >= dtm.datetime.strptime(w['to'], '%Y-%m-%dT%H:%MZ').replace(tzinfo=dtm.timezone.utc): continue    # window already over
        if published.get(cat, {}).get('from') == w['from']: continue                                                # already published
        out.append((cat, str(day)))
    return out
if __name__ == '__main__':
    data = sys.argv[1]; models = sys.argv[2] if len(sys.argv) > 2 else 'models'
    try: pub = json.load(open(os.path.join(data, 'harrington_meta.json'))).get('cats', {})
    except Exception: pub = {}
    if not isinstance(pub, dict): pub = {}
    for cat, day in plan(dtm.datetime.now(dtm.timezone.utc), pub, lambda c: os.path.isfile(os.path.join(models, c + '.joblib'))): print(cat, day)
