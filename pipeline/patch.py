# Harrington Weather - small text patches that let the race scripts run unchanged in two new modes.
# Design: Michael Hugh Harrington (Sets, cascades, multi-line, multi-size Complexity). Patent Pending.
#
# The race scripts are kept exactly as they were raced (race/<category>/). Nothing in their model code is edited.
# These patches only (1) record the fitted models when the race script trains, and (2) let the HRRR fetch script
# fetch a single day for the live forecast, and the MOS fetch fetch only the years the frozen model needs.
import os, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def race_path(cat, kind):
    names = {'rt': f'{cat}_rt.py', 'hrrr': f'hrrr_{cat}.py', 'fetch': f'{cat}_fetch.py'}
    return os.path.join(ROOT, 'race', cat, names[kind])

def insert_before(text, startswith, block):
    lines = text.split('\n')
    for i, l in enumerate(lines):
        if l.startswith(startswith):
            return '\n'.join(lines[:i] + block.strip('\n').split('\n') + lines[i:])
    raise ValueError(f'anchor not found: {startswith!r}')

def insert_after(text, startswith, block):
    lines = text.split('\n')
    for i, l in enumerate(lines):
        if l.startswith(startswith):
            return '\n'.join(lines[:i + 1] + block.strip('\n').split('\n') + lines[i + 1:])
    raise ValueError(f'anchor not found: {startswith!r}')

# ---------- training: record the models the race fits on the learn years (2015-2016) ----------
TRAIN_HOOKS = r'''
# --- Harrington Weather freeze hooks (record the learn-year models; the race logic itself is unchanged) ---
import joblib
_REC = {'oof': [], 'sets': [], 'lfit': []}
_hgb0 = hgb
def hgb(Xa, t, sel):
    m = _hgb0(Xa, t, sel)
    if sel is tr: _REC['oof'].append(m)          # the model fitted on all learn years: the one that forecasts new days
    return m
def sets_cascade(Z, t, base):                    # identical to the race's sets_cascade, plus recording of the full fits
    out = base.copy(); rec = {}
    for g in np.unique(Z[:, -1]):
        m = Z[:, -1] == g
        for yv in (2015, 2016, None):
            trm = tr & m & ((yr != yv) if yv else True); r_ = (m & tr & (yr == yv)) if yv else (m & ~tr)
            npos = t[trm].sum()
            if npos < 30 or r_.sum() == 0: continue
            mu, sd = Z[trm, :-1].mean(0), Z[trm, :-1].std(0) + 1e-6
            lr = LogisticRegression(C=0.5, max_iter=3000).fit((Z[trm, :-1] - mu) / sd, t[trm]); a = npos / (npos + 200.0)
            out[r_] = a * lr.predict_proba((Z[r_, :-1] - mu) / sd)[:, 1] + (1 - a) * base[r_]
            if yv is None: rec[float(g)] = (mu, sd, lr, a)
    _REC['sets'].append(rec); return out
'''
LFIT_HOOK = r'''
def lfit(Fx, t, V):                              # identical to the race's lfit, plus recording
    Fx = np.nan_to_num(np.asarray(Fx, np.float32)); mu, sd = Fx[V].mean(0), Fx[V].std(0) + 1e-6
    lr = LogisticRegression(C=0.5, max_iter=3000).fit((Fx[V] - mu) / sd, t[V])
    _REC['lfit'].append((mu, sd, lr))
    return lr.predict_proba((Fx - mu) / sd)[:, 1].astype(np.float32)
'''
def train_text(cat, out_model):
    t = open(race_path(cat, 'rt')).read()
    # only the learn, settings and 2025 check years are downloaded, so the 2025 test stands in for the blind period
    t = insert_after(t, 'tr = (yr >= 2015)', 'te = fin.copy()  # Harrington Weather: blind years not downloaded for freezing')
    # the score table is printed for the 2025 final-test year only (the blind years are not downloaded for freezing)
    old = "(('BLIND 2019-2024', te), ('FINAL 2025', fin))"
    assert old in t
    t = t.replace(old, "(('FINAL 2025', fin),)")
    t = insert_before(t, 'P = {}', TRAIN_HOOKS)
    t = insert_before(t, 'p_mos = lfit(', LFIT_HOOK)
    t += f'''
# --- Harrington Weather: save the frozen model ---
import sklearn
assert len(_REC['lfit']) == 4                    # p_mos, p_hrrr, p_ours, p_both: ours is the third
joblib.dump({{'cat': {cat!r}, 'oof': _REC['oof'], 'sets': _REC['sets'], 'ours': _REC['lfit'][2], 'CLIM': CLIM,
             'sklearn': sklearn.__version__,
             'check': {{'day': np.array([str(days[i]) for i in di[fin]]), 'sid': si[fin], 'p': p_ours[fin]}}}},
            {out_model!r}, compress=3)
log('frozen model saved', {out_model!r}, 'oof models', len(_REC['oof']), 'sets', len(_REC['sets']))
'''
    return t

# ---------- live: single-day HRRR fetch ----------
def hrrr_day_text(cat):
    t = open(race_path(cat, 'hrrr')).read()
    return insert_before(t, 'for k, day in enumerate(days):',
                         "if os.environ.get('DAYS'): days = [dtm.date.fromisoformat(x) for x in os.environ['DAYS'].split(',')]  # Harrington Weather: chosen days")

def fetch_text(cat):
    t = open(race_path(cat, 'fetch')).read()
    a = 'for y in range(2015, 2026)]'
    assert a in t
    t = t.replace(a, "for y in [int(v) for v in os.environ.get('MOSY', '2017,2018,2025').split(',')]]")
    # be gentle with the Iowa Environmental Mesonet's free service: two downloads at a time
    assert 'ThreadPoolExecutor(3)' in t and 'ThreadPoolExecutor(4)' in t
    return t.replace('ThreadPoolExecutor(3)', 'ThreadPoolExecutor(2)').replace('ThreadPoolExecutor(4)', 'ThreadPoolExecutor(2)')

# ---------- live: the model section of the race script, run with the frozen models ----------
REPLAY_HOOKS = r'''
# --- Harrington Weather replay hooks: use the frozen models instead of fitting ---
_IO = [0]; _IS = [0]
def oof(Xa, t):
    m = _M['oof'][_IO[0]]; _IO[0] += 1
    return m.predict_proba(Xa)[:, 1].astype(np.float32)
def sets_cascade(Z, t, base):
    rec = _M['sets'][_IS[0]]; _IS[0] += 1; out = base.copy()
    for g, (mu, sd, lr, a) in rec.items():
        m = Z[:, -1] == g
        if m.any(): out[m] = a * lr.predict_proba((Z[m, :-1] - mu) / sd)[:, 1] + (1 - a) * base[m]
    return out
'''
def live_fragments(cat):
    t = open(race_path(cat, 'rt')).read().split('\n')
    pick = lambda pref: [l for l in t if l.startswith(pref)]
    pre = pick('ENV = ') + pick('EHL = ') + pick('def env(') + pick('def vis(') + pick('lat = ') + pick('reg = ')
    i0 = next(i for i, l in enumerate(t) if l.startswith('def R(a)'))
    i1 = next(i for i, l in enumerate(t) if l.startswith('cx = '))
    frag = [l for l in t[i0:i1 + 1] if not l.startswith('np.savez(')]
    frag = insert_before('\n'.join(frag), 'P = {}', REPLAY_HOOKS)
    return '\n'.join(pre), frag
