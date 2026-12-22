# Harrington Weather - the city watch log: the checks made before a new log is published, and the two small files the
# log page reads. Python standard library only, because it runs in the publish job (the only job that may write).
# Design: Michael Hugh Harrington. Patent Pending. Measured values only.
#
# accept(<incoming folder>, <data folder>):
#   1. the new log must be well formed (every field checked);
#   2. nothing already published may be rewritten: every published row must still be there, its forecast fields
#      unchanged, and NOAA's forecast and the outcome unchanged once they have been filled in;
#   3. a new row may only be a forecast whose window had not started when it was made;
#   then data/watch/log.csv is replaced, and recent.json (the last three forecast days) and summary.json (the running
#   score per city and forecast) are built from the accepted log.
# Usage: python3 watch_pages.py <incoming folder> <data folder>      (validate_data.py calls accept() the same way)
import csv, json, os, re, sys

FIELDS = ['day', 'target', 'sid', 'window_from', 'window_to', 'made_utc', 'ours_p', 'ours_cut', 'ours_call',
          'mos_run', 'mos_call', 'mos_detail', 'obs', 'obs_detail', 'status', 'checked_utc']
FROZEN = FIELDS[:9]                       # written with the forecast, never changed afterwards
ONCE = ('mos_call', 'obs')                # empty at first; once filled in, never changed
TARGETS = ('fog', 'snow', 'rain', 'cold', 'ice')
MAX_BYTES = 40_000_000; MAX_ROWS = 400_000; RECENT_DAYS = 3
ISO = re.compile(r'^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}Z$'); DAY = re.compile(r'^\d{4}-\d{2}-\d{2}$'); SID = re.compile(r'^[A-Z0-9]{3,4}$')
PROB = re.compile(r'^[01]\.\d{4}$'); TEXT = re.compile(r'^[A-Za-z0-9 .,:;%/()=+\-]{0,160}$')

def read_log(path):
    if not os.path.isfile(path): return []
    with open(path, newline='', encoding='utf-8') as f:
        r = csv.DictReader(f)
        if r.fieldnames != FIELDS: raise ValueError('unexpected columns in ' + path)
        return [dict(x) for x in r]
def write_log(path, rows):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator='\n'); w.writeheader(); w.writerows(rows)
def key(r): return (r['day'], r['target'], r['sid'])

def check_row(r, sids, old=None):
    # old: stations no longer watched, each with the last night it was logged; their rows up to that night stay valid
    if not DAY.match(r['day']) or r['target'] not in TARGETS or not SID.match(r['sid']): return 'bad day, forecast or station'
    if r['sid'] not in sids and not (old and r['sid'] in old and r['day'] <= old[r['sid']]): return 'bad day, forecast or station'
    if not all(ISO.match(r[k]) for k in ('window_from', 'window_to', 'made_utc')) or not r['window_from'] < r['window_to']: return 'bad time'
    if not r['made_utc'] < r['window_from']: return 'forecast made after its window started'
    if not PROB.match(r['ours_p']) or not PROB.match(r['ours_cut']) or not (0.0 <= float(r['ours_p']) <= 1.0) or not (0.0 < float(r['ours_cut']) < 1.0): return 'bad chance'
    if r['ours_call'] != ('1' if float(r['ours_p']) >= float(r['ours_cut']) else '0'): return 'yes/no does not match the chance and the cut-off'
    if r['mos_call'] not in ('', '0', '1') or r['obs'] not in ('', '0', '1'): return 'bad yes/no'
    if r['mos_run'] != '' and r['mos_run'] != r['day'] + 'T18:00Z': return 'bad MOS run'
    if not TEXT.match(r['mos_detail']) or not TEXT.match(r['obs_detail']): return 'unexpected text'
    if r['status'] not in ('open', 'scored', 'no reports'): return 'bad status'
    if r['status'] == 'open' and r['checked_utc'] != '': return 'open row with a check time'
    if r['status'] != 'open' and not ISO.match(r['checked_utc']): return 'closed row without a check time'
    if r['status'] == 'scored' and r['obs'] == '': return 'scored row without an outcome'
    if r['status'] == 'no reports' and r['obs'] != '': return 'row without reports has an outcome'
    if r['checked_utc'] != '' and not r['checked_utc'] > r['window_to']: return 'checked before its window ended'
    return None

def tally(rows):
    """Hits, false alarms, misses and correct 'no' calls, for ours and for NOAA, on the rows where both made a call and
    the outcome is known - the same rows for both, as in the races."""
    t = dict(n=0, events=0, ours=dict(hit=0, false_alarm=0, miss=0, correct_no=0), noaa=dict(hit=0, false_alarm=0, miss=0, correct_no=0))
    for r in rows:
        if r['obs'] == '' or r['mos_call'] == '': continue
        t['n'] += 1; y = r['obs'] == '1'; t['events'] += y
        for who, call in (('ours', r['ours_call'] == '1'), ('noaa', r['mos_call'] == '1')):
            t[who]['hit' if (call and y) else 'false_alarm' if call else 'miss' if y else 'correct_no'] += 1
    return t

def pages(rows, cities):
    days = sorted({r['day'] for r in rows}); recent = set(days[-RECENT_DAYS:])
    rec = dict(days=sorted(recent), rows=[r for r in rows if r['day'] in recent])
    by_city = {c['city']: {s['sid'] for s in c['stations']} for c in cities['cities']}; all_sids = set().union(*by_city.values()) if by_city else set()
    def block(sel):
        return dict(all=tally(sel), by_target={t: tally([r for r in sel if r['target'] == t]) for t in TARGETS})
    summ = dict(first_day=days[0] if days else '', last_day=days[-1] if days else '', rows=len(rows), open=sum(r['status'] == 'open' for r in rows),
                stations=block([r for r in rows if r['sid'] in all_sids]),          # every station counted once
                cities={c: block([r for r in rows if r['sid'] in s]) for c, s in by_city.items()})
    return rec, summ

def accept(src, dst):
    new_f = os.path.join(src, 'watch', 'log.csv'); old_f = os.path.join(dst, 'watch', 'log.csv'); cit_f = os.path.join(dst, 'watch', 'cities.json')
    if not os.path.isfile(new_f): print('watch log: nothing new'); return True
    def refuse(msg): print('WATCH LOG REFUSED: ' + msg + ' (the published log is kept as it is)'); return False
    if os.path.islink(new_f) or os.path.getsize(new_f) > MAX_BYTES: return refuse('file too large')
    try: cities = json.load(open(cit_f)); new = read_log(new_f); old = read_log(old_f)
    except Exception as e: return refuse('cannot read: ' + str(e)[:80])
    sids = {s['sid'] for c in cities['cities'] for s in c['stations']}
    gone = {s['sid']: str(s.get('last_night', '')) for c in cities['cities'] for s in c.get('no_noaa', [])}
    if len(new) > MAX_ROWS: return refuse('too many rows')
    seen = {}
    for r in new:
        if set(r) != set(FIELDS) or any(not isinstance(v, str) for v in r.values()): return refuse('unexpected row')
        why = check_row(r, sids, gone)
        if why: return refuse(why + ' in row ' + '/'.join(key(r)))
        if key(r) in seen: return refuse('row twice: ' + '/'.join(key(r)))
        seen[key(r)] = r
    for o in old:
        n = seen.get(key(o))
        if n is None: return refuse('a published row is missing: ' + '/'.join(key(o)))
        if any(n[k] != o[k] for k in FROZEN): return refuse('a published forecast was changed: ' + '/'.join(key(o)))
        if any(o[k] != '' and n[k] != o[k] for k in ONCE): return refuse('a published result was changed: ' + '/'.join(key(o)))
        if o['status'] != 'open' and any(n[k] != o[k] for k in FIELDS): return refuse('a closed row was changed: ' + '/'.join(key(o)))
    new.sort(key=lambda r: (r['day'], TARGETS.index(r['target']), r['sid']))
    rec, summ = pages(new, cities)
    os.makedirs(os.path.join(dst, 'watch'), exist_ok=True); write_log(old_f, new)
    json.dump(rec, open(os.path.join(dst, 'watch', 'recent.json'), 'w'), separators=(',', ':'))
    json.dump(summ, open(os.path.join(dst, 'watch', 'summary.json'), 'w'), indent=1)
    print('watch log accepted:', len(new), 'rows,', len(new) - len(old), 'new,', summ['open'], 'open')
    return True

if __name__ == '__main__':
    accept(sys.argv[1], sys.argv[2])
