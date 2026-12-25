# Harrington Weather - checks a freshly computed forecast before it is published to the app.
# Runs in the publish job, which holds the only write permission and runs no outside code (Python standard library only).
# Anything unexpected stops the publish, and the app keeps showing NOAA instead.
# Usage: python3 validate_data.py <incoming folder> <data folder>
import json, os, re, shutil, sys

CATS = {'tornado', 'fog', 'snow', 'rain', 'wind', 'hail', 'thunder', 'heat', 'humid', 'cold', 'ice'}
MAX_BYTES = 8_000_000; MAX_CELLS = 60_000
ISO = re.compile(r'^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}Z$'); DAY = re.compile(r'^\d{4}-\d{2}-\d{2}$')

def fail(msg): sys.exit('REFUSED: ' + msg)

def main(src, dst):
    g, m = os.path.join(src, 'harrington.geojson'), os.path.join(src, 'harrington_meta.json')
    for f in (g, m):
        if not os.path.isfile(f) or os.path.islink(f): fail(f'missing file {f}')
        if os.path.getsize(f) > MAX_BYTES: fail(f'{f} is too large')
    fc = json.load(open(g)); meta = json.load(open(m))
    if set(fc) != {'type', 'features'} or fc['type'] != 'FeatureCollection' or not isinstance(fc['features'], list): fail('not a feature collection')
    if len(fc['features']) > MAX_CELLS: fail('too many cells')
    seen = set()
    for f in fc['features']:
        if set(f) != {'type', 'geometry', 'properties'} or f['type'] != 'Feature': fail('unexpected feature')
        p = f['properties']
        if set(p) != {'cat', 'p'} or p['cat'] not in CATS: fail('unexpected properties')
        if not isinstance(p['p'], (int, float)) or isinstance(p['p'], bool) or not (0.0 <= p['p'] <= 1.0): fail('chance outside 0-1')
        geo = f['geometry']
        if set(geo) != {'type', 'coordinates'} or geo['type'] != 'Polygon' or len(geo['coordinates']) != 1: fail('unexpected geometry')
        ring = geo['coordinates'][0]
        if not (6 <= len(ring) <= 12) or ring[0] != ring[-1]: fail('not a hex cell')  # cells on an icosahedron edge carry extra corners
        for pt in ring:
            if len(pt) != 2 or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in pt): fail('bad coordinate')
            if not (-180 <= pt[0] <= -50 and 15 <= pt[1] <= 60): fail('cell outside the forecast area')
        seen.add(p['cat'])
    if set(meta) != {'run', 'day', 'cells', 'cats'}: fail('unexpected meta fields')
    if not (isinstance(meta['run'], str) and ISO.match(meta['run'])) or not (isinstance(meta['day'], str) and DAY.match(meta['day'])): fail('bad run time')
    if meta['cells'] != len(fc['features']): fail('cell count does not match')
    if not isinstance(meta['cats'], dict) or not set(meta['cats']) <= CATS or not seen <= set(meta['cats']): fail('unexpected categories')
    for w in meta['cats'].values():
        if set(w) != {'from', 'to'} or not all(isinstance(v, str) and ISO.match(v) for v in w.values()) or not w['from'] < w['to']: fail('bad forecast window')
    # An empty forecast never replaces a forecast already published for the same day (for example when a repeat run
    # could not reach NOAA's files).
    old = os.path.join(dst, 'harrington_meta.json')
    if not meta['cats'] and os.path.isfile(old):
        try: prev = json.load(open(old))
        except Exception: prev = {}
        if isinstance(prev, dict) and prev.get('day') == meta['day'] and prev.get('cats'):
            print('incoming forecast is empty; keeping the forecast already published for', meta['day']); return
    os.makedirs(dst, exist_ok=True)
    for f in (g, m): shutil.copyfile(f, os.path.join(dst, os.path.basename(f)))
    print('forecast accepted:', len(fc['features']), 'cells,', sorted(meta['cats']))

AHEAD = {c + k for c in ('snow', 'rain') for k in '2345'}
def ahead(src, dst):
    """the two- and three-day files; refused files leave the published ones as they are"""
    g, m = os.path.join(src, 'harrington_ahead.geojson'), os.path.join(src, 'harrington_ahead_meta.json')
    for f in (g, m):
        if not os.path.isfile(f) or os.path.islink(f): raise ValueError('missing file')
        if os.path.getsize(f) > MAX_BYTES: raise ValueError('file too large')
    fc = json.load(open(g)); meta = json.load(open(m)); num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    if set(fc) != {'type', 'features'} or fc['type'] != 'FeatureCollection' or not isinstance(fc['features'], list) or len(fc['features']) > MAX_CELLS: raise ValueError('not a feature collection')
    if set(meta) != {'cells', 'cats'} or meta['cells'] != len(fc['features']) or not isinstance(meta['cats'], dict) or not set(meta['cats']) <= AHEAD: raise ValueError('unexpected meta')
    for w in meta['cats'].values():
        if set(w) != {'from', 'to', 'made'} or not all(isinstance(v, str) and ISO.match(v) for v in w.values()) or not w['made'] < w['from'] < w['to']: raise ValueError('bad forecast window')
    for f in fc['features']:
        if set(f) != {'type', 'geometry', 'properties'} or f['type'] != 'Feature': raise ValueError('unexpected feature')
        p, geo = f['properties'], f['geometry']
        if set(p) != {'cat', 'p'} or p['cat'] not in meta['cats'] or not num(p['p']) or not 0.0 <= p['p'] <= 1.0: raise ValueError('unexpected properties')
        if set(geo) != {'type', 'coordinates'} or geo['type'] != 'Polygon' or len(geo['coordinates']) != 1: raise ValueError('unexpected geometry')
        ring = geo['coordinates'][0]
        if not 6 <= len(ring) <= 12 or ring[0] != ring[-1] or not all(len(q) == 2 and num(q[0]) and num(q[1]) and -180 <= q[0] <= -50 and 15 <= q[1] <= 60 for q in ring): raise ValueError('not a hex cell')
    for f in (g, m): shutil.copyfile(f, os.path.join(dst, os.path.basename(f)))
    print('two- to five-day forecast accepted:', len(fc['features']), 'cells,', sorted(meta['cats']))

def pop(src, dst):
    """NOAA's chance of rain: whole numbers only, one per map cell"""
    f = os.path.join(src, 'noaa_pop.json')
    if not os.path.isfile(f) or os.path.islink(f) or os.path.getsize(f) > MAX_BYTES: raise ValueError('missing or too large')
    d = json.load(open(f)); n = len(json.load(open(os.path.join(dst, 'pop_cells.json'))))
    if set(d) != {'cells', 'periods'} or d['cells'] != n or not isinstance(d['periods'], list) or not 1 <= len(d['periods']) <= 12: raise ValueError('unexpected content')
    for q in d['periods']:
        if set(q) != {'from', 'to', 'made', 'p'} or not all(isinstance(q[k], str) and ISO.match(q[k]) for k in ('from', 'to', 'made')) or not q['from'] < q['to']: raise ValueError('bad period')
        if len(q['p']) != n or not all(type(x) is int and -1 <= x <= 100 for x in q['p']): raise ValueError('bad values')
    shutil.copyfile(f, os.path.join(dst, 'noaa_pop.json')); print('NOAA chance of rain accepted:', len(d['periods']), 'periods')

FINE = {'fog', 'snow', 'rain', 'tornado', 'hail', 'sighail', 'wind'} | {c + k for c in ('snow', 'rain', 'cold', 'heat', 'humid') for k in '2345'}
def fine(src, dst):
    """the small cells: whole numbers only, one per map cell"""
    f = os.path.join(src, 'harrington_fine.json')
    if not os.path.isfile(f) or os.path.islink(f) or os.path.getsize(f) > MAX_BYTES: raise ValueError('missing or too large')
    d = json.load(open(f)); n = len(json.load(open(os.path.join(dst, 'pop_cells.json'))))
    if set(d) != {'cells', 'sets'} or d['cells'] != n or not isinstance(d['sets'], dict) or not set(d['sets']) <= FINE: raise ValueError('unexpected content')
    for w in d['sets'].values():
        if set(w) != {'from', 'to', 'made', 'p'} or not all(isinstance(w[k], str) and ISO.match(w[k]) for k in ('from', 'to', 'made')) or not w['from'] < w['to']: raise ValueError('bad window')
        if len(w['p']) != n or not all(type(x) is int and -1 <= x <= 100 for x in w['p']): raise ValueError('bad values')
    shutil.copyfile(f, os.path.join(dst, 'harrington_fine.json')); print('small cells accepted:', sorted(d['sets']))

if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
    try: ahead(sys.argv[1], sys.argv[2])
    except Exception as e: print('TWO- TO FIVE-DAY FORECAST REFUSED:', str(e)[:200])
    # The city watch log is checked by its own rules (pipeline/watch_pages.py); a log that fails them is left out and
    # the published log stays as it is.
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    try:
        import watch_pages
        watch_pages.accept(sys.argv[1], sys.argv[2])
    except Exception as e:                      # a problem with the log must never stop the forecasts from being published
        print('WATCH LOG REFUSED: the check itself failed:', str(e)[:200])
    try: pop(sys.argv[1], sys.argv[2])
    except Exception as e: print("NOAA'S CHANCE OF RAIN REFUSED:", str(e)[:200])
    try: fine(sys.argv[1], sys.argv[2])
    except Exception as e: print('SMALL CELLS REFUSED:', str(e)[:200])
