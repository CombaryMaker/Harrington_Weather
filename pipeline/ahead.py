# Harrington Weather - plans and builds the two- to five-day forecasts (snow and heavy rain). Patent Pending.
# Day names: evening = 00-06 UTC that follows date D (6 pm to midnight Central on date D).
#   two days:   tomorrow evening, from the HRRR 18 UTC run of D-1 (complete about 19:35 UTC) and ECMWF's 12 UTC ensemble (about 20:05 UTC; also for 3 to 5 days)
#   three to five days: the evenings after that, from the GFS 18 UTC run of D-2, D-3 and D-4 (complete about 22:03 UTC)
# Snow only October to April, as raced. Output: harrington_ahead.geojson (hex cells: cat, p) and harrington_ahead_meta.json
# (per forecast: from, to = the evening; made = when it was issued). Kept apart from tonight's files, so a problem here never
# touches tonight's forecasts. A forecast that is already published is carried over until its evening has ended.
# Usage: python ahead.py plan <data folder> <models folder>        python ahead.py build <csv folder> <out folder> <run time> <data folder>
import csv, glob, json, os, re, sys, datetime as dtm
import h3
from build_hexes import ISO, WINDOWS, station_cells, window
from plan import COLD_MONTHS
KEYS = {f'{c}{k}': (c, k) for k in (2, 3, 4, 5) for c in ('snow', 'rain')}
READY = {2: dtm.time(20, 10), 3: dtm.time(22, 5), 4: dtm.time(22, 9), 5: dtm.time(22, 9)}
utc = lambda s: dtm.datetime.strptime(s, ISO).replace(tzinfo=dtm.timezone.utc)
def published(data):
    try:
        m = json.load(open(os.path.join(data, 'harrington_ahead_meta.json')))['cats']; return m if isinstance(m, dict) else {}
    except (OSError, ValueError, KeyError, TypeError): return {}
def plan(now, pub, have_model):
    out = []
    for key, (cat, lead) in KEYS.items():
        if not have_model(key): continue
        run = now.date() - dtm.timedelta(days=0 if now.time() >= READY[lead] else 1); D = run + dtm.timedelta(days=lead - 1)
        if cat == 'snow' and D.month not in COLD_MONTHS: continue
        w = window(cat, D)
        if now >= utc(w['from']) or pub.get(key, {}).get('from') == w['from']: continue      # begun already, or already published
        out.append((key, str(D)))
    return out
def build(indir, outdir, run_time, data):
    now = utc(run_time); feats = []; cats = {}; pub = published(data)
    for fn in sorted(glob.glob(os.path.join(indir, '*.csv'))):
        m = re.fullmatch(r'((?:snow|rain)[2-5])_(\d{4}-\d{2}-\d{2})\.csv', os.path.basename(fn))
        if not m: continue
        key = m.group(1); rows = list(csv.DictReader(open(fn)))
        if not rows: continue
        cats[key] = {**window(KEYS[key][0], dtm.date.fromisoformat(m.group(2))), 'made': run_time}
        for c, p in station_cells(rows).items():
            if not (0.10 <= p <= 1.0): continue                                              # the app shows nothing below a 10% chance
            ring = [(round(lng, 4), round(lat, 4)) for lat, lng in h3.cell_to_boundary(c)]; ring.append(ring[0])
            feats.append({'type': 'Feature', 'geometry': {'type': 'Polygon', 'coordinates': [ring]}, 'properties': {'cat': key, 'p': round(p, 3)}})
    new = sorted(cats)
    try:
        old = json.load(open(os.path.join(data, 'harrington_ahead.geojson')))['features']
        for key, w in pub.items():
            # yesterday's forecast of the same kind is replaced by the new one; what it said for its evening is then covered by
            # the newer, shorter-range forecast of that evening
            if key in cats or key not in KEYS or now >= utc(w['to']): continue
            cats[key] = {k: w[k] for k in ('from', 'to', 'made')}; feats += [f for f in old if f['properties'].get('cat') == key]
    except (OSError, ValueError, KeyError, TypeError): pass
    os.makedirs(outdir, exist_ok=True)
    json.dump({'type': 'FeatureCollection', 'features': feats}, open(os.path.join(outdir, 'harrington_ahead.geojson'), 'w'), separators=(',', ':'))
    json.dump({'cells': len(feats), 'cats': {k: cats[k] for k in KEYS if k in cats}}, open(os.path.join(outdir, 'harrington_ahead_meta.json'), 'w'))
    print('two to five days ahead: cells', len(feats), '| new:', new, '| carried over:', [k for k in cats if k not in new])
if __name__ == '__main__':
    if sys.argv[1] == 'plan':
        for k, d in plan(dtm.datetime.now(dtm.timezone.utc), published(sys.argv[2]), lambda k: os.path.isfile(os.path.join(sys.argv[3], k + '.joblib'))): print(k, d)
    else: build(*sys.argv[2:6])
