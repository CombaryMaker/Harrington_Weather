# Harrington Weather - the smaller map cells (about 28 miles across) shown when the map is zoomed in (fog, snow, heavy rain) or always (tornado, hail, wind). sighail: hail of 2 inches or more, shown in the hail box.
# The same frozen models, run at the middle of each small cell from the weather model's own fields there. Patent Pending.
# Usage: python fine.py <csv folder> <out folder> <run time> <data folder>      CSV names as in build_hexes.py / ahead.py
import csv, glob, json, os, re, sys, datetime as dtm
from build_hexes import window
def main(indir, outdir, run_time, data):
    n = len(json.load(open(os.path.join(data, 'pop_cells.json')))); sets = {}
    land = {r['sid'] for r in csv.DictReader(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'race', 'cells', 'stations.csv'))) if r['land'] == '1'}   # tested on land only
    for fn in sorted(glob.glob(os.path.join(indir, '*.csv'))):
        m = re.fullmatch(r'((fog|snow|rain|cold|heat|humid|tornado|sighail|hail|wind)[2-5]?)_(\d{4}-\d{2}-\d{2})\.csv', os.path.basename(fn))
        if not m: continue
        p = [-1] * n
        for r in csv.DictReader(open(fn)):
            if r['sid'] in land: p[int(r['sid'][1:])] = int(round(100 * float(r['p'])))
        sets[m.group(1)] = {**window('hail' if m.group(2) == 'sighail' else m.group(2), dtm.date.fromisoformat(m.group(3))), 'made': run_time, 'p': p}
    new = sorted(sets)
    try:
        for k, w in json.load(open(os.path.join(data, 'harrington_fine.json')))['sets'].items():
            if k not in sets and w['to'] > run_time: sets[k] = w
    except (OSError, ValueError, KeyError, TypeError): pass
    os.makedirs(outdir, exist_ok=True); json.dump({'cells': n, 'sets': sets}, open(os.path.join(outdir, 'harrington_fine.json'), 'w'), separators=(',', ':'))
    print('small cells: new', new, '| carried over', [k for k in sets if k not in new])
if __name__ == '__main__': main(*sys.argv[1:5])
