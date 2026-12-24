# Harrington Weather - the city watch log: a public record of our forecasts for eight cities, made before the weather
# happens, with NOAA's own forecast of the same thing and what the airport stations then reported.
# Design: Michael Hugh Harrington (Sets, cascades, multi-line, multi-size Complexity). Patent Pending.
# Measured values only: our chance is the frozen race model's output, NOAA's forecast is its GFS MOS station guidance as
# issued, and what happened is read from the station reports with the same rules the races used.
#
# The eight cities: Seattle, Dallas-Fort Worth, New York, Chicago, Madison, Atlanta, Denver, Salt Lake City. Each city is
# covered by every one of the 384 forecast stations within 100 miles of it that has a NOAA station forecast (data/watch/cities.json).
# Forecasts logged now: the five night forecasts (fog, snow, heavy rain, cold, freezing rain). Hail, severe wind and the
# three summer forecasts are not in the log yet.
#
# One row per forecast day, forecast and station, in data/watch/log.csv:
#   written when our forecast is made   day, target, sid, window_from, window_to, made_utc, ours_p, ours_cut, ours_call
#   filled in after the window ends     mos_run, mos_call, mos_detail (NOAA GFS MOS 18 UTC cycle, issued about 22 UTC,
#                                       after our forecast), obs, obs_detail (station reports), status, checked_utc
# A row is only written while its window has not started. The publish job refuses any change to the first group of
# fields, and any change to mos_call or obs once they are filled, so the public history of the file is the proof of timing.
#
# ours_call is yes when our chance reaches the forecast's cut-off (pipeline/watch_cuts.json): the yes/no cut-off the
# frozen model's own freeze run chose on 2017-2018, the settings years, exactly as the races did.
#
# Since 23 Dec 2026 snow and heavy rain are made with the ladder (our own earlier forecasts for the same evening) and have their own
# cut-off, chosen on 2024-2025 (pipeline/freeze_ladder1.py). Rows written before keep theirs.
#
# Usage:
#   python watch.py setup                                  -> data/watch/cities.json and pipeline/watch_cuts.json (run once)
#   python watch.py run <out folder> <data folder> <incoming folder> <run time YYYY-MM-DDTHH:MMZ>
#        adds the forecasts just computed (out/<category>_<day>.csv), checks the rows whose window has ended, and writes
#        <incoming>/watch/log.csv. The publish job checks that file and builds the page files from it (watch_pages.py).
import sys, os, io, re, csv, json, glob, math, time, datetime as dtm
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, 'race', 'five'))
from build_hexes import window, ISO
from wxcalc import wind_chill
from watch_pages import FIELDS, read_log, write_log

CITIES = [('Seattle', 47.6062, -122.3321), ('Dallas-Fort Worth', 32.8998, -97.0403), ('New York', 40.7128, -74.0060), ('Chicago', 41.8781, -87.6298),
          ('Madison', 43.0731, -89.4012), ('Atlanta', 33.7490, -84.3880), ('Denver', 39.7392, -104.9903), ('Salt Lake City', 40.7608, -111.8910)]
MILES = 100.0
# A station is watched only where NOAA issues its own station forecast (GFS MOS), so every row has both forecasts.
# NOAA's archive holds no GFS MOS for these two (0 rows for 8 to 22 Dec 2026; Salt Lake City and Provo have 1,239 each).
# They were logged on the first night only; their rows stay in the log and close without a NOAA forecast.
NO_NOAA = ('U16', 'DPG'); NO_NOAA_LAST = '2026-12-22'
TARGETS = ('fog', 'snow', 'rain', 'cold', 'ice')
SETTLE = dtm.timedelta(minutes=45)      # wait this long after a window ends before reading the station reports
GIVE_UP = dtm.timedelta(hours=36)       # after this long, a row still missing reports or NOAA's forecast is closed as it is
IEM = 'https://mesonet.agron.iastate.edu/cgi-bin/request/'
def parse(t): return dtm.datetime.strptime(t, ISO).replace(tzinfo=dtm.timezone.utc)
def miles(la0, lo0, la1, lo1):
    a, b, c, d = map(math.radians, (la0, lo0, la1, lo1)); h = math.sin((c - a) / 2) ** 2 + math.cos(a) * math.cos(c) * math.sin((d - b) / 2) ** 2
    return 3958.8 * 2 * math.asin(math.sqrt(h))
def stations(): return pd.read_csv(os.path.join(ROOT, 'race', 'five', 'stations.csv'))
def watch_sids():
    return sorted({s['sid'] for c in json.load(open(os.path.join(ROOT, 'data', 'watch', 'cities.json')))['cities'] for s in c['stations']})

# ---------------------------------------------------------------------------------------------------------------------
# setup: the station list of each city, and each forecast's yes/no cut-off
# ---------------------------------------------------------------------------------------------------------------------
OURS_ROW = {'heat': 'Ours, version 2', 'hail': 'Ours real-time, multi-size Complexity + fine', 'wind': 'Ours real-time, multi-size Complexity + fine'}
def cut_of(cat):
    """The yes/no cut-off the freeze run of this model chose on 2017-2018. The freeze log gives how many 2025 rows the
    cut-off warned (hits + false alarms), and the model file holds its own 2025 forecasts for exactly those scored rows,
    so the cut-off is the N-th highest of them: the lowest chance that was still a yes."""
    import joblib
    name = OURS_ROW.get(cat, 'Ours, multi-size Complexity'); pre = {'hail': 'AREA 1in ', 'wind': 'AREA any '}.get(cat, '')
    row = [x for x in open(os.path.join(ROOT, 'models', f'{cat}_freeze_log.txt')).read().split('\n') if f'{pre}FINAL 2025: {name}' in x]
    assert len(row) == 1, (cat, len(row)); hits, fa, miss = (int(v) for v in row[0].split()[-3:]); n = hits + fa
    p = joblib.load(os.path.join(ROOT, 'models', f'{cat}.joblib'))['check']['p']
    if isinstance(p, dict): p = p[{'hail': '1in', 'wind': 'any'}[cat]]
    p = np.sort(np.asarray(p, np.float64))[::-1]; cut = float(p[n - 1])
    assert int((p >= cut).sum()) == n, (cat, 'tie at the cut-off', int((p >= cut).sum()), n)
    c4 = math.ceil(cut * 1e4 - 1e-9) / 1e4      # the log holds chances to four decimals; the cut-off is rounded up to match
    return dict(cut=c4, cut_exact=cut, next_lower_2025_forecast=float(p[n]), warned_2025=n, rows_2025=int(len(p)), hits_2025=hits, false_alarms_2025=fa,
                misses_2025=miss, yes_at_4_decimals_2025=int((np.round(p, 4) >= c4).sum()), source=f'models/{cat}_freeze_log.txt, row "{pre}FINAL 2025: {name}"')
def setup():
    ST = stations(); out = []
    for name, la, lo in CITIES:
        d = [(miles(la, lo, r.lat, r.lon), r) for r in ST.itertuples()]
        near = [dict(sid=r.sid, name=str(r.name).title(), st=r.st, lat=float(r.lat), lon=float(r.lon), miles=int(round(m))) for m, r in sorted(d, key=lambda x: x[0]) if m <= MILES]
        out.append(dict(city=name, lat=la, lon=lo, stations=[x for x in near if x['sid'] not in NO_NOAA],
                        no_noaa=[dict(x, last_night=NO_NOAA_LAST) for x in near if x['sid'] in NO_NOAA]))
    os.makedirs(os.path.join(ROOT, 'data', 'watch'), exist_ok=True)
    json.dump(dict(rule=f'every forecast station within {MILES:.0f} miles of the city for which NOAA issues its own station forecast (GFS MOS)', targets=list(TARGETS), cities=out),
              open(os.path.join(ROOT, 'data', 'watch', 'cities.json'), 'w'), indent=1)
    cats = [c for c in ('fog', 'snow', 'rain', 'cold', 'ice', 'thunder', 'heat', 'humid', 'hail', 'wind') if os.path.isfile(os.path.join(ROOT, 'models', f'{c}.joblib'))]
    cuts = {c: cut_of(c) for c in cats}
    json.dump(dict(note='yes/no cut-off of each frozen model: chosen on 2017-2018 in its freeze run, recovered by watch.py setup', cuts=cuts),
              open(os.path.join(HERE, 'watch_cuts.json'), 'w'), indent=1)
    for c in out: print(f"{c['city']:18s}", ', '.join(f"{s['sid']} {s['miles']} mi" for s in c['stations']), ('| not watched: ' + ', '.join(s['sid'] for s in c['no_noaa'])) if c['no_noaa'] else '')
    for c, v in cuts.items(): print(f"{c:8s} cut-off {v['cut']:.4f}  (2025: {v['warned_2025']} yes of {v['rows_2025']} rows; {v['yes_at_4_decimals_2025']} yes at four decimals)")

# ---------------------------------------------------------------------------------------------------------------------
# downloads (public Iowa Environmental Mesonet archive of NOAA data, the same requests the races made)
# ---------------------------------------------------------------------------------------------------------------------
def get(url):
    import requests
    for a in range(5):
        try:
            r = requests.get(url, timeout=120)
            if r.status_code == 200: return r.text
        except Exception: pass
        time.sleep(6 * (a + 1))
    return None
def reports(sids, day, fields, types):
    """Airport station reports for the UTC day after <day> (the windows 00-06 and 06-12 UTC both lie in it)."""
    d1 = day + dtm.timedelta(days=1); d2 = day + dtm.timedelta(days=2); out = []
    for i in range(0, len(sids), 12):
        q = '&'.join(f'station={s}' for s in sids[i:i + 12]) + ''.join(f'&data={f}' for f in fields)
        t = get(f'{IEM}asos.py?{q}&year1={d1.year}&month1={d1.month}&day1={d1.day}&year2={d2.year}&month2={d2.month}&day2={d2.day}'
                f'&tz=Etc/UTC&format=onlycomma' + ''.join(f'&report_type={x}' for x in types) + '&missing=empty')
        if not t or not t.startswith('station'): return None
        out.append(pd.read_csv(io.StringIO(t), low_memory=False))
    return pd.concat(out, ignore_index=True)
def mos(sid, day):
    """NOAA GFS MOS for one station, the 18 UTC cycle of <day>, as issued."""
    t = get(f'{IEM}mos.py?station=K{sid}&model=GFS&sts={day:%Y-%m-%d}T00:00Z&ets={day:%Y-%m-%d}T23:59Z&format=csv')
    if not t or not t.startswith('runtime'): return None
    A = pd.read_csv(io.StringIO(t), low_memory=False)
    if A.empty: return A
    rt = pd.to_datetime(A.runtime); A['lead'] = ((pd.to_datetime(A.ftime) - rt).dt.total_seconds() / 3600).round()
    return A[(rt.dt.date == day) & (rt.dt.hour == 18)].copy()

# ---------------------------------------------------------------------------------------------------------------------
# what happened: the same event rules as the races (race/fog/fog_rt.py, race/snow/snow_rt.py, race/rain/rain_rt.py,
# race/five/fetch5.py and race5.py). Each returns {sid: (enough reports, event, text)} for the night of <day>.
# ---------------------------------------------------------------------------------------------------------------------
SNOW = re.compile(r'(?<!BL)(?<!DR)SN')
def truth_fog(A, day):       # reports: vsby, routine and special. 06-12 UTC, at least 4 reports; fog = lowest visibility below 1/2 mile
    A = A[['station', 'valid', 'vsby']].dropna().copy(); A['t'] = pd.to_datetime(A.valid); h = A.t.dt.hour
    A = A[(h >= 6) & (h <= 11) | ((h == 12) & (A.t.dt.minute == 0))]; A = A[(A.t - pd.Timedelta(days=1)).dt.date == day]
    g = A.groupby('station').vsby.agg(['min', 'count'])
    return {s: (bool(r['count'] >= 4), bool(r['min'] < 0.5), f"lowest visibility {r['min']:g} mi, {int(r['count'])} reports") for s, r in g.iterrows()}
def evening(A, day):         # routine reports 00:01 to 06:00 UTC: melted precipitation total, number of reports, snow reported
    A = A.copy(); A['t'] = pd.to_datetime(A.valid); A['p'] = pd.to_numeric(A.p01i, errors='coerce').fillna(0.0)
    A['sn'] = A.wxcodes.fillna('').astype(str).str.contains(SNOW); sh = A.t - pd.Timedelta(minutes=1)
    A = A[(sh.dt.hour < 6) & ((sh - pd.Timedelta(days=1)).dt.date == day)]
    return A.groupby('station').agg(s=('p', 'sum'), c=('p', 'size'), sn=('sn', 'max'))
def truth_snow(A, day):      # at least 5 routine reports; snow = snow reported and at least 0.10 inch of melted precipitation
    return {s: (bool(r.c >= 5), bool((np.float32(r.s) >= np.float32(0.10)) and r.sn), f"{r.s:.2f} in melted, snow {'reported' if r.sn else 'not reported'}, {int(r.c)} reports")
            for s, r in evening(A, day).iterrows()}
def truth_rain(A, day):      # at least 5 routine reports; heavy rain = at least 0.50 inch
    return {s: (bool(r.c >= 5), bool(np.float32(r.s) >= np.float32(0.5)), f"{r.s:.2f} in, {int(r.c)} reports") for s, r in evening(A, day).iterrows()}
def five(A, day):            # reports: tmpf, dwpf, sknt, wxcodes, routine and special; reduced as in race/five/fetch5.py
    A = A.copy(); A['t'] = pd.to_datetime(A.valid) - pd.Timedelta(minutes=1); h = A.t.dt.hour
    for c in ('tmpf', 'dwpf', 'sknt'): A[c] = pd.to_numeric(A[c], errors='coerce')
    A.loc[(A.tmpf < -60) | (A.tmpf > 130), 'tmpf'] = np.nan
    A.loc[(A.sknt < 0) | (A.sknt > 100), 'sknt'] = np.nan
    A['fz'] = A.wxcodes.fillna('').astype(str).str.contains('FZRA|FZDZ'); A['wc'] = wind_chill(A.tmpf.values, A.sknt.values * 1.15078)
    same = (A.t - pd.Timedelta(days=1)).dt.date == day
    ev = A[(h < 6) & same].groupby('station').agg(n_ev=('tmpf', 'size'), fz=('fz', 'max'))
    ng = A[(h >= 6) & (h < 12) & same].groupby('station').agg(n_ng=('wc', 'count'), wcmin=('wc', 'min'))
    return ev, ng
def truth_ice(A, day):       # 00-06 UTC, at least 5 reports; freezing rain or freezing drizzle in any report
    return {s: (bool(r.n_ev >= 5), bool(r.fz), f"freezing rain {'reported' if r.fz else 'not reported'}, {int(r.n_ev)} reports") for s, r in five(A, day)[0].iterrows()}
def truth_cold(A, day):      # 06-12 UTC, at least 5 reports with a wind chill; cold = lowest wind chill 0 F or lower
    return {s: (bool(r.n_ng >= 5), bool(np.float32(r.wcmin) <= 0.0) if r.n_ng > 0 else False,
                (f"lowest wind chill {r.wcmin:.0f} F, " if r.n_ng > 0 else '') + f"{int(r.n_ng)} reports") for s, r in five(A, day)[1].iterrows()}

# ---------------------------------------------------------------------------------------------------------------------
# NOAA's forecast as issued: GFS MOS, 18 UTC cycle, the "raw" opponent of each race. Each returns None when MOS did not
# give what the race needed (the race left those rows out), else (yes/no, text).
# ---------------------------------------------------------------------------------------------------------------------
def num(M, col, lead):
    if col not in M.columns: return float('nan')
    v = pd.to_numeric(M[col][M.lead == lead], errors='coerce').values
    return float(v[-1]) if len(v) else float('nan')
def clean(v): return float('nan') if (v != v or abs(v) >= 900) else v
def mos_fog(M):              # visibility category at 06, 09 and 12 UTC; yes if any is category 1 (below 1/2 mile)
    v = [num(M, 'vis', L) for L in (12, 15, 18)]
    if any(x != x for x in v): return None
    return min(v) <= 1, 'visibility category ' + '/'.join(f'{x:.0f}' for x in v) + ' at 06/09/12 UTC (1 = below 1/2 mile)'
def mos_rain(M):             # 6-hour amount category for 00-06 UTC; yes if category 4 or more (0.50 inch or more)
    q, p = num(M, 'q06', 12), num(M, 'p06', 12)
    if q != q or p != p: return None
    return q >= 4, f'amount category {q:.0f} (4 = 0.50 in or more), chance of precipitation {p:.0f}%'
def mos_snow(M):             # amount category 2 or more (0.10 inch or more) and MOS says snow (snow chance 50%+ or type S)
    W = M[M.lead.isin([6, 9, 12])]
    if W.empty or not (M.lead == 12).any(): return None
    pos = pd.to_numeric(W.pos, errors='coerce').mean(); isS = W.typ.fillna('').astype(str).str.strip().eq('S').any()
    q, p = num(M, 'q06', 12), num(M, 'p06', 12)
    if p != p or pos != pos: return None
    return bool((q >= 2) and ((pos >= 50) or isS)), f"amount category {'none' if q != q else format(q, '.0f')} (2 = 0.10 in or more), snow chance {pos:.0f}%, type S {'yes' if isS else 'no'}"
def mos_cold(M):             # wind chill from MOS temperature and wind at 06, 09, 12 UTC and from its overnight low; yes if 0 F or lower
    mt = np.array([clean(num(M, 'tmp', L)) for L in (12, 15, 18)]); mw = np.array([clean(num(M, 'wsp', L)) for L in (12, 15, 18)]) * 1.15078
    nx = clean(num(M, 'n_x', 18))
    if mt[0] != mt[0]: return None
    with np.errstate(all='ignore'):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            tmn = np.nanmin(mt); tmn2 = min(nx, tmn) if nx == nx else tmn; wmx = np.nanmax(mw)
            mwc = float(np.fmin(np.nanmin(wind_chill(mt, mw)), wind_chill(tmn2, wmx)))
    if mwc != mwc: return False, 'wind chill not given'
    return mwc <= 0.0, f'lowest wind chill {mwc:.0f} F (from MOS temperature and wind)'
def mos_ice(M):              # some precipitation in 00-06 UTC (amount category 1 or more) and precipitation type Z at 00, 03 or 06 UTC
    q, p, t12, z12 = num(M, 'q06', 12), num(M, 'p06', 12), clean(num(M, 'tmp', 12)), num(M, 'poz', 12)
    if t12 != t12 or p != p or z12 != z12: return None
    W = M[M.lead.isin([6, 9, 12]) & M.typ.notna()]; isz = W.typ.astype(str).str.strip().eq('Z').any() if len(W) else False
    return bool((q >= 1) and isz), f"amount category {'none' if q != q else format(q, '.0f')}, freezing type {'yes' if isz else 'no'}"
TRUTH = {'fog': truth_fog, 'snow': truth_snow, 'rain': truth_rain, 'cold': truth_cold, 'ice': truth_ice}
MOS = {'fog': mos_fog, 'snow': mos_snow, 'rain': mos_rain, 'cold': mos_cold, 'ice': mos_ice}
REPORTS = {'fog': (('vsby',), (3, 4)), 'snow': (('p01i', 'wxcodes', 'tmpf'), (3,)), 'rain': (('p01i', 'wxcodes', 'tmpf'), (3,)),
           'cold': (('tmpf', 'dwpf', 'sknt', 'wxcodes'), (3, 4)), 'ice': (('tmpf', 'dwpf', 'sknt', 'wxcodes'), (3, 4))}

# ---------------------------------------------------------------------------------------------------------------------
# the log
# ---------------------------------------------------------------------------------------------------------------------
def add_forecasts(outdir, rows, now, sids, cuts):
    lf = os.path.join(outdir, 'ladder.txt'); ladder = set(open(lf).read().split()) if os.path.exists(lf) else set()    # made with the ladder: own cut-off
    wf = os.path.join(outdir, 'world.txt'); world = set(open(wf).read().split()) if os.path.exists(wf) else set()          # and with ECMWF's ensemble: again its own
    gf = os.path.join(outdir, 'ingr.txt'); ingr = set(open(gf).read().split()) if os.path.exists(gf) else set()             # and with the ingredients: again its own
    have = {(r['day'], r['target'], r['sid']) for r in rows}; added = 0
    for f in sorted(glob.glob(os.path.join(outdir, '*_*.csv'))):
        m = re.fullmatch(r'([a-z]+)_(\d{4}-\d{2}-\d{2})\.csv', os.path.basename(f))
        if not m or m.group(1) not in TARGETS: continue
        cat, day = m.group(1), m.group(2); w = window(cat, dtm.date.fromisoformat(day))
        if now >= parse(w['from']): print(f'watch: {cat} {day} not logged, its window has already started'); continue
        P = pd.read_csv(f); P = P[P.sid.isin(sids)]; cut = cuts[cat + '_ingr' if cat in ingr else cat + '_world' if cat in world else cat + '_ladder' if cat in ladder else cat]['cut']
        for r in P.itertuples():
            if (day, cat, r.sid) in have: continue
            p = round(float(r.p), 4)
            rows.append(dict(day=day, target=cat, sid=r.sid, window_from=w['from'], window_to=w['to'], made_utc=now.strftime(ISO), ours_p=f'{p:.4f}',
                             ours_cut=f'{cut:.4f}', ours_call='1' if p >= cut else '0', mos_run='', mos_call='', mos_detail='', obs='', obs_detail='',
                             status='open', checked_utc='')); added += 1
    return added
def check_rows(rows, now):
    todo = [r for r in rows if r['status'] == 'open' and now >= parse(r['window_to']) + SETTLE]; done = 0
    for day in sorted({r['day'] for r in todo}):
        d = dtm.date.fromisoformat(day); R = [r for r in todo if r['day'] == day]; sids = sorted({r['sid'] for r in R})
        M = {s: mos(s, d) for s in sids if s not in NO_NOAA and any(r['sid'] == s and r['mos_call'] == '' and r['mos_detail'] == '' for r in R)}
        cache = {}
        for r in R:
            late = now >= parse(r['window_to']) + GIVE_UP
            if r['mos_call'] == '' and r['mos_detail'] == '':
                A = M.get(r['sid'])
                if r['sid'] in NO_NOAA: r['mos_detail'] = 'NOAA issues no MOS for this station'
                elif A is not None and not A.empty:
                    v = MOS[r['target']](A); r['mos_run'] = f'{day}T18:00Z'
                    if v is None: r['mos_detail'] = 'MOS did not give this forecast'
                    else: r['mos_call'] = '1' if v[0] else '0'; r['mos_detail'] = v[1]
                elif late: r['mos_detail'] = 'MOS not found'      # not in the archive yet: the row waits, up to GIVE_UP, and is never closed early
            if r['obs'] == '':
                key = REPORTS[r['target']]
                if key not in cache:
                    A = reports(sids, d, *key); cache[key] = A
                A = cache[key]
                if A is not None:
                    t = TRUTH[r['target']](A, d).get(r['sid'])
                    if t is not None and t[0]: r['obs'] = '1' if t[1] else '0'; r['obs_detail'] = t[2]
                    elif late: r['obs_detail'] = (t[2] if t else 'no reports') + ', too few to count'
            mos_done = r['mos_call'] != '' or r['mos_detail'] != ''
            if r['obs'] != '' and mos_done: r['status'] = 'scored'
            elif late: r['status'] = 'scored' if r['obs'] != '' else 'no reports'
            if r['status'] != 'open': r['checked_utc'] = now.strftime(ISO); done += 1
    return done
def run(outdir, data, incoming, run_time):
    now = parse(run_time); rows = read_log(os.path.join(data, 'watch', 'log.csv'))
    cuts = json.load(open(os.path.join(HERE, 'watch_cuts.json')))['cuts']; sids = set(watch_sids())
    a = add_forecasts(outdir, rows, now, sids, cuts); c = check_rows(rows, now)
    rows.sort(key=lambda r: (r['day'], TARGETS.index(r['target']), r['sid']))
    os.makedirs(os.path.join(incoming, 'watch'), exist_ok=True); write_log(os.path.join(incoming, 'watch', 'log.csv'), rows)
    print(f'watch: {a} forecasts added, {c} rows checked, {len(rows)} rows in the log, {sum(r["status"] == "open" for r in rows)} still open')

if __name__ == '__main__':
    if sys.argv[1] == 'setup': setup()
    elif sys.argv[1] == 'run': run(*sys.argv[2:6])
    else: sys.exit(__doc__ or 'usage: watch.py setup | run <out> <data> <incoming> <run time>')
