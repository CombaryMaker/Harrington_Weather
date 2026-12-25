# Harrington Weather - turns the day's Harrington forecasts into the hex map file the app reads.
# Design: Michael Hugh Harrington (Sets, cascades, multi-line, multi-size Complexity). Patent Pending.
# Measured model outputs only: every hex value is a forecast probability produced by the frozen race models.
#
# Usage: python build_hexes.py <in folder> <out folder> <run time YYYY-MM-DDTHH:MMZ> [published data folder]
# Input: one CSV per forecast in the in folder, named <category>_<YYYY-MM-DD>.csv (the UTC date of the HRRR run):
#   station categories (fog, snow, rain; written by live.py; thunder, heat, humid, cold, ice; written by live5.py and
#   live_heat.py):                                                  columns lat, lon, p
#   area categories (hail, wind; written by live_storm.py):         columns lat0, lon0, lat1, lon1, p  (2.5-degree areas)
# Output: harrington.geojson (hex cells, properties cat and p) and harrington_meta.json (run time and, per category,
# the forecast window; the app stops showing a category when its window has ended).
# Categories not computed in this run are carried over from the published data folder while their window is still open.
# Hex cells use the open H3 grid (resolution 3, about 12,000 square km per cell).
import csv, json, os, re, sys, glob, datetime as dtm
import h3

RES = 3
# Forecast windows exactly as scored in the races, in hours (UTC) after 00 UTC of the forecast day.
WINDOWS = {
    'fog': (30, 36),    # 06-12 UTC next morning (midnight to 6 am Central): dense fog
    'snow': (24, 30),   # 00-06 UTC (6 pm to midnight Central): snow, about an inch or more
    'rain': (24, 30),   # 00-06 UTC (6 pm to midnight Central): half an inch of rain or more
    'wind': (12, 36),   # 12 UTC to 12 UTC: severe thunderstorm wind in the 2.5-degree area
    'hail': (12, 36),   # 12 UTC to 12 UTC: hail one inch and larger in the 2.5-degree area
    'tornado': (12, 36),  # 12 UTC to 12 UTC: a tornado within 25 miles of the middle of the cell
    'thunder': (18, 24),  # 18-00 UTC (noon to 6 pm Central): thunder reported at or near the station
    'heat': (18, 24),     # 18-00 UTC: heat index of 100 F or more
    'humid': (18, 24),    # 18-00 UTC: dew point of 70 F or more
    'ice': (24, 30),      # 00-06 UTC (6 pm to midnight Central): freezing rain or freezing drizzle
    'cold': (30, 36),     # 06-12 UTC next morning (midnight to 6 am Central): wind chill of 0 F or lower
}
ISO = '%Y-%m-%dT%H:%MZ'
def window(cat, day):
    day0 = dtm.datetime.combine(day, dtm.time(0), dtm.timezone.utc); h0, h1 = WINDOWS[cat]
    return {'from': (day0 + dtm.timedelta(hours=h0)).strftime(ISO), 'to': (day0 + dtm.timedelta(hours=h1)).strftime(ISO)}

def station_cells(rows):
    # Each station fills its own cell and the ring around it. A cell holding a station keeps that
    # station's value; a ring cell shared by two stations takes the higher chance.
    best = {}  # cell -> (distance rank, p)
    for r in rows:
        p = float(r['p']); c0 = h3.latlng_to_cell(float(r['lat']), float(r['lon']), RES)
        for c in h3.grid_disk(c0, 1):
            d = 0 if c == c0 else 1
            old = best.get(c)
            if old is None or d < old[0] or (d == old[0] and p > old[1]): best[c] = (d, p)
    return {c: v[1] for c, v in best.items()}

def area_cells(rows):
    # Each hex cell whose centre lies in a 2.5-degree area takes that area's chance.
    best = {}
    for r in rows:
        la0, lo0, la1, lo1 = (float(r[k]) for k in ('lat0', 'lon0', 'lat1', 'lon1')); p = float(r['p'])
        poly = h3.LatLngPoly([(la0, lo0), (la0, lo1), (la1, lo1), (la1, lo0)])
        for c in h3.polygon_to_cells(poly, RES):
            best[c] = max(best.get(c, 0.0), p)
    return best

def main(indir, outdir, run_time, published=None):
    now = dtm.datetime.strptime(run_time, ISO).replace(tzinfo=dtm.timezone.utc)
    feats = []; cats = {}; days = []
    for fn in sorted(glob.glob(os.path.join(indir, '*.csv'))):
        m = re.fullmatch(r'([a-z]+)_(\d{4}-\d{2}-\d{2})\.csv', os.path.basename(fn))
        if not m or m.group(1) not in WINDOWS: continue
        cat, day = m.group(1), dtm.date.fromisoformat(m.group(2))
        rows = list(csv.DictReader(open(fn)))
        if not rows: continue
        cats[cat] = window(cat, day); days.append(str(day))
        cells = {r['cell']: float(r['p']) for r in rows} if 'cell' in rows[0] else area_cells(rows) if 'lat0' in rows[0] else station_cells(rows)
        for c, p in cells.items():
            if not ((0.02 if cat == 'tornado' else 0.05 if cat in ('hail', 'wind') and 'cell' in rows[0] else 0.10) <= p <= 1.0): continue  # the app shows nothing below a 10% chance (tornado 2%, hail and wind 5%, as NOAA's outlook)
            ring = [(round(lng, 4), round(lat, 4)) for lat, lng in h3.cell_to_boundary(c)]; ring.append(ring[0])
            feats.append({'type': 'Feature', 'geometry': {'type': 'Polygon', 'coordinates': [ring]},
                          'properties': {'cat': cat, 'p': round(p, 3)}})
    new = sorted(cats); old_meta = None
    if published:
        try:
            old_meta = json.load(open(os.path.join(published, 'harrington_meta.json')))
            old_fc = json.load(open(os.path.join(published, 'harrington.geojson')))
            for cat, w in old_meta.get('cats', {}).items():
                if cat in cats or cat not in WINDOWS: continue
                if now >= dtm.datetime.strptime(w['to'], ISO).replace(tzinfo=dtm.timezone.utc): continue   # window over: dropped
                cats[cat] = {'from': w['from'], 'to': w['to']}
                feats += [{'type': 'Feature', 'geometry': f['geometry'], 'properties': {'cat': cat, 'p': f['properties']['p']}}
                          for f in old_fc['features'] if f['properties'].get('cat') == cat]
        except (OSError, ValueError, KeyError, TypeError): old_meta = None
    # with nothing new computed, the published run time and day stay as they were
    keep_old = not new and old_meta is not None and isinstance(old_meta.get('run'), str) and isinstance(old_meta.get('day'), str)
    meta = {'run': old_meta['run'] if keep_old else run_time, 'day': old_meta['day'] if keep_old else (max(days) if days else run_time[:10]),
            'cells': len(feats), 'cats': {c: cats[c] for c in WINDOWS if c in cats}}
    os.makedirs(outdir, exist_ok=True)
    json.dump({'type': 'FeatureCollection', 'features': feats}, open(os.path.join(outdir, 'harrington.geojson'), 'w'), separators=(',', ':'))
    json.dump(meta, open(os.path.join(outdir, 'harrington_meta.json'), 'w'))
    print('hex cells written:', len(feats), '| new:', new, '| carried over:', [c for c in cats if c not in new])

if __name__ == '__main__':
    main(*sys.argv[1:])
