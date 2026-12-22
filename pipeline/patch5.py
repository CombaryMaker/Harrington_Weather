# Harrington Weather - text patches for the five station races added on 22 December 2026 (thunderstorms, freezing rain,
# heat, humidity, cold), in the same way as patch.py does it for the first five forecasts.
# Design: Michael Hugh Harrington (Sets, cascades, multi-line, multi-size Complexity). Patent Pending.
#
# The race scripts are kept exactly as they were raced (race/five/). Nothing in their model code is edited. These patches
# only (1) record the fitted models when a race script trains, (2) let the HRRR fetch script fetch chosen days, and
# (3) run the model section of a race script with the frozen models instead of fitting.
import os
from patch import insert_before, insert_after

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIVE = os.path.join(ROOT, 'race', 'five')
# category in the app -> (race script, its target name, HRRR input set, months it was raced in)
RACES = {
    'thunder': ('race5.py', 'thunder', 'pm', (5, 6, 7, 8, 9)),
    'humid':   ('race5.py', 'humid', 'pm', (5, 6, 7, 8, 9)),
    'heat':    ('heat2.py', 'heat', 'pm', (5, 6, 7, 8, 9)),          # heat is version 2 of the heat race
    'cold':    ('race5.py', 'cold', 'night', (10, 11, 12, 1, 2, 3, 4)),
    'ice':     ('race5.py', 'ice', 'night', (10, 11, 12, 1, 2, 3, 4)),
}
def text(name): return open(os.path.join(FIVE, name)).read()

# ---------- training: record the models the race fits on the learn years ----------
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
            if npos < 30 or r_.sum() == 0 or npos == trm.sum(): continue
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
    """race5.py for thunder, humid, cold or ice, with the recording hooks and a save at the end"""
    script, target, hset, months = RACES[cat]; assert script == 'race5.py'
    t = text(script)
    t = insert_before(t, 'P = {}; PS = {}', TRAIN_HOOKS)
    t = insert_before(t, 'p_mos = lfit(', LFIT_HOOK)
    return t + f'''
# --- Harrington Weather: save the frozen model ---
import sklearn
assert len(_REC['lfit']) == 4                    # p_mos, p_hrrr, p_ours, p_both: ours is the third
joblib.dump({{'cat': {cat!r}, 'oof': _REC['oof'], 'sets': _REC['sets'], 'ours': _REC['lfit'][2], 'CLIM': CLIM, 'layout': LAY,
             'sklearn': sklearn.__version__,
             'check': {{'day': np.array([str(days[i]) for i in di[fin]]), 'sid': si[fin], 'p': p_ours[fin]}}}},
            {out_model!r}, compress=3)
log('frozen model saved', {out_model!r}, 'oof models', len(_REC['oof']), 'sets', len(_REC['sets']))
'''

# ---------- live: HRRR fetch for chosen days ----------
def hrrr_day_text():
    return insert_before(text('hrrr5.py'), 'for k, day in enumerate(days):',
                         "if os.environ.get('DAYS'): days = [dtm.date.fromisoformat(x) for x in os.environ['DAYS'].split(',')]  # Harrington Weather: chosen days")

# ---------- live: the model section of race5.py, run with the frozen models ----------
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
def cut(t, first, last, include_last=True):
    """the lines of t from the first line starting with `first` to the first later line starting with `last`"""
    L = t.split('\n'); a = next(i for i, l in enumerate(L) if l.startswith(first)); b = next(i for i in range(a + 1, len(L)) if L[i].startswith(last))
    return '\n'.join(L[a:b + 1 if include_last else b])
def live_fragments(cat):
    """(pre, frag): the race's own helper code (inputs, data lines, regimes) and its model section up to the Complexity inputs"""
    script, target, hset, months = RACES[cat]; assert script == 'race5.py'
    t = text(script)
    pre = cut(t, 'clim = CLIM[mon, si]', 'def hgb(', include_last=False)
    frag = REPLAY_HOOKS + cut(t, 'P = {}; PS = {}', 'cx = np.column_stack(')
    return pre, frag

# ---------- heat (version 2 of the heat race, race/five/heat2.py) ----------
HEAT_LFIT_HOOK = r"""
def lfit(Fx, t, Vfit, apply=None):               # identical to the race's lfit, plus recording
    Fx = np.nan_to_num(np.asarray(Fx, np.float32)); mu, sd = Fx[Vfit].mean(0), Fx[Vfit].std(0) + 1e-6
    m = LogisticRegression(C=0.5, max_iter=3000).fit((Fx[Vfit] - mu) / sd, t[Vfit]); A = slice(None) if apply is None else apply
    _REC['lfit'].append((mu, sd, m))
    return m.predict_proba((Fx[A] - mu) / sd)[:, 1].astype(np.float32)
"""
def heat_train_text():
    """heat2.py with the recording hooks; it is run three times, as raced: lines, eval, final"""
    t = text('heat2.py')
    t = insert_before(t, 'V1_SIZE = ', TRAIN_HOOKS)
    return insert_before(t, 'def at_hit_rate(', HEAT_LFIT_HOOK)
def heat_live_fragments():
    """(pre, names, build): the race's own input code, its lists of line names, and its build() function"""
    t = text('heat2.py')
    pre = cut(t, 'clim = CLIM[mon, si]', 'def hgb(', include_last=False)
    names = cut(t, 'V1_SIZE = ', 'V1_ST = ')
    build = cut(t, 'def build(', 'def lfit(', include_last=False)
    return pre, names, REPLAY_HOOKS + build
