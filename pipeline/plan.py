# Harrington Weather - decides which Harrington forecasts to compute now. Prints one line per forecast: "<category> <day>".
# A forecast is computed when its frozen model exists, NOAA's HRRR run for it is out, its forecast window has not ended,
# and it is not already published.
#   hail, wind:       HRRR 11 UTC run (last storm-forecast hour posted about 12:30 UTC) -> the day's 12 UTC to 12 UTC window
#   fog, rain, snow:  HRRR 18 UTC run (complete about 19:30 UTC) -> tonight's windows; snow only October to April, as raced
# Usage: python plan.py <published data folder> [models folder]
import sys, os, json, datetime as dtm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_hexes import WINDOWS, window
READY = {'hail': dtm.time(12, 40), 'wind': dtm.time(12, 40), 'fog': dtm.time(19, 40), 'rain': dtm.time(19, 40), 'snow': dtm.time(19, 40)}
def plan(now, published, have_model):
    out = []
    for cat in WINDOWS:
        if not have_model(cat): continue
        day = now.date() if now.time() >= READY[cat] else now.date() - dtm.timedelta(days=1)
        if cat == 'snow' and 5 <= day.month <= 9: continue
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
