# Harrington Weather - turns the day's Harrington forecasts into the hex map file the app reads.
# Design: Michael Hugh Harrington (Sets, cascades, multi-line, multi-size Complexity). Patent Pending.
# Measured model outputs only: every hex value is a forecast probability produced by the race-tested models.
#
# Input: one CSV per category in out/, written by the live forecast run:
#   station categories (fog, snow, rain): columns lat, lon, p
#   area categories (hail, wind, 2.5-degree areas): columns lat0, lon0, lat1, lon1, p
# Output: data/harrington.geojson (hex cells, properties cat, p, window) and data/harrington_meta.json
# Hex cells use the open H3 grid (resolution 3, about 12,000 square km per cell).
import csv, json, os, sys, datetime as dtm
import h3

RES = 3
WINDOWS = {  # forecast windows, as scored in the races (Central time)
    'fog': 'Tonight, midnight to 6 am Central', 'snow': 'Tonight, 6 pm to midnight Central',
    'rain': 'Tonight, 6 pm to midnight Central (half an inch or more)',
    'wind': 'Today', 'hail': 'Today',
}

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
    best = {}
    for r in rows:
        la0, lo0, la1, lo1 = (float(r[k]) for k in ('lat0', 'lon0', 'lat1', 'lon1')); p = float(r['p'])
        poly = h3.LatLngPoly([(la0, lo0), (la0, lo1), (la1, lo1), (la1, lo0)])
        for c in h3.polygon_to_cells(poly, RES):
            best[c] = max(best.get(c, 0.0), p)
    return best

def main(indir='out', outdir='data', run_time=None):
    feats = []; cats = []
    for cat in WINDOWS:
        fn = os.path.join(indir, f'{cat}.csv')
        if not os.path.exists(fn): continue
        rows = list(csv.DictReader(open(fn)))
        if not rows: continue
        cats.append(cat)
        cells = area_cells(rows) if rows and 'lat0' in rows[0] else station_cells(rows)
        for c, p in cells.items():
            if p < 0.10: continue  # the app shows nothing below a 10% chance
            ring = [(lng, lat) for lat, lng in h3.cell_to_boundary(c)]; ring.append(ring[0])
            feats.append({'type': 'Feature', 'geometry': {'type': 'Polygon', 'coordinates': [ring]},
                          'properties': {'cat': cat, 'p': round(p, 3), 'window': WINDOWS[cat]}})
    os.makedirs(outdir, exist_ok=True)
    json.dump({'type': 'FeatureCollection', 'features': feats}, open(os.path.join(outdir, 'harrington.geojson'), 'w'), separators=(',', ':'))
    run = run_time or dtm.datetime.now(dtm.timezone.utc).isoformat(timespec='minutes')
    json.dump({'run': run, 'cells': len(feats), 'cats': cats}, open(os.path.join(outdir, 'harrington_meta.json'), 'w'))
    print('hex cells written:', len(feats))

if __name__ == '__main__':
    main(*sys.argv[1:])
