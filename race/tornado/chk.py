import zipfile, io, shapefile, collections, datetime as dtm, os, re, requests, numpy as np, csv
c = collections.defaultdict(collections.Counter)
for y in range(2022, 2027):
    for m in range(1, 12):
        for d in (4, 11, 18, 25):
            f = f'spc/{y}{m:02d}{d:02d}_d1_1300.zip'
            if not os.path.exists(f): c[y]['nofile'] += 1; continue
            z = zipfile.ZipFile(f)
            for s in z.namelist():
                if s.endswith('.dbf') and ('torn' in s.lower() or 'cig' in s.lower()):
                    r = shapefile.Reader(dbf=io.BytesIO(z.read(s)))
                    for q in r.records(): a = q.as_dict(); c[y][(re.sub(r'day1otlk_\d+_\d+_', '', os.path.basename(s))[:14], a.get('DN'), a.get('LABEL'))] += 1
for y in c: print(y, dict(c[y]))
B = np.load('base.npz'); S = B['d1_1300'][:, 0]; yr = np.array([dtm.date.fromordinal(int(d)).year for d in B['days']])
for y in range(2019, 2027): w = (yr == y) & ~np.isnan(S[:, 0]); print(y, 'days with a tornado area %.3f' % (S[w].max(1) > 0).mean(), 'mean chance %.5f' % S[w].mean(), 'event share %.5f' % B['y'][w].mean(), 'days at 10%% or more %d' % (S[w].max(1) >= .1).sum())
late = tot = 0; bad = []
for i in range(0, 1370, 9):
    d = dtm.date(2022, 7, 25) + dtm.timedelta(i)
    if d > dtm.date(2026, 11, 28): break
    try: h = requests.get(f'http://data.nadocast.com/{d:%Y%m}/{d:%Y%m%d}/t0z/', timeout=30).text
    except Exception: continue
    m = re.search(r'conus_tornado_abs_calib_\d+_t00z_f12-35\.grib2".*?(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)', h, re.S)
    if m: t = dtm.datetime.fromisoformat(m[1]); tot += 1; k = t >= dtm.datetime(d.year, d.month, d.day, 13); late += k; bad += [(str(d), m[1])] if k else []
print('Nadocast 00 UTC files checked', tot, 'published after 13 UTC', late, bad[:12])
n12 = n = 0
for r in csv.DictReader(open('torn_1950_2025.csv')):
    if r['yr'] in ('2023', '2024', '2025'): h = (int(r['time'][:2]) + 6) % 24; n += 1; n12 += h == 12
print('tornadoes starting 12-13 UTC (before the 13 UTC outlook begins):', n12, 'of', n)
