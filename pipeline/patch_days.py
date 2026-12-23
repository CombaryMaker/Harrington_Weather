# Harrington Weather - lets the two- and three-day race scripts (race/days/, not edited) run in two new modes:
#   freeze: train as raced and record the fitted models        live: replay the frozen models for one new evening
# Design: Michael Hugh Harrington (Sets, cascades, multi-line, multi-size Complexity). Patent Pending.
import os
from patch import insert_before
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETS = {'snow2': ('snow', 2), 'rain2': ('rain', 2), 'snow3': ('snow', 3), 'rain3': ('rain', 3)}
def script(key): cat, lead = SETS[key]; return open(os.path.join(ROOT, 'race', 'days', f'{cat}_day{lead}.py')).read()
RECORD = r'''
# --- Harrington Weather freeze hooks: the race logic is unchanged, the models that forecast new days are recorded ---
_REC = {'oof': [], 'sets': []}; _hgb0 = hgb; _sets0 = sets_cascade
def hgb(Xa, t, sel):
    m = _hgb0(Xa, t, sel)
    if sel is tr: _REC['oof'].append(m)          # the model fitted on all learn years
    return m
def sets_cascade(Z, t, base):
    rec = {}
    for g in np.unique(Z[:, -1]):                # the full fits of the race's sets_cascade, made once more for the record
        trm = tr & (Z[:, -1] == g); npos = t[trm].sum()
        if npos < 30 or (~tr & (Z[:, -1] == g)).sum() == 0: continue
        mu, sd = Z[trm, :-1].mean(0), Z[trm, :-1].std(0) + 1e-6
        rec[float(g)] = (mu, sd, LogisticRegression(C=0.5, max_iter=3000).fit((Z[trm, :-1] - mu) / sd, t[trm]), npos / (npos + 200.0))
    _REC['sets'].append(rec); return _sets0(Z, t, base)
'''
# The last step (multi-size cross-check). Day 2: fitted on 2021, as raced. Day 3: the race re-tunes it every year on the two years
# before; for the live forecasts these are 2024 and 2025, the last two complete years.
SAVE = r'''
# --- Harrington Weather: save the frozen model ---
import joblib, sklearn
_V = va if LEAD == 2 else ((yr >= 2024) & (yr <= 2025) & ok)
_X = np.nan_to_num(np.asarray(cx, np.float32)); _mu, _sd = _X[_V].mean(0), _X[_V].std(0) + 1e-6
_lr = LogisticRegression(C=0.5, max_iter=3000).fit((_X[_V] - _mu) / _sd, y[_V]); _p = _lr.predict_proba((_X - _mu) / _sd)[:, 1].astype(np.float32)
if LEAD == 2: assert np.abs(_p - p_ours).max() == 0, 'the last step differs from the race'
_c = (yr == 2025) & ok
joblib.dump({'cat': KEY, 'oof': _REC['oof'], 'sets': _REC['sets'], 'ours': (_mu, _sd, _lr), 'CLIM': CLIM, 'sklearn': sklearn.__version__,
             'check': {'day': np.array([str(days[i]) for i in di[_c]]), 'sid': si[_c], 'p': _p[_c]}}, OUT, compress=3)
log('frozen', KEY, 'line and stack models', len(_REC['oof']), 'cascades', len(_REC['sets']), 'last step fitted on', sorted(set(yr[_V].tolist())), 'rows', int(_V.sum()))
'''
def freeze_text(key):
    return insert_before(script(key), 'SZ = ', RECORD) + '\n' + SAVE
REPLAY = r'''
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
P = {}
'''
def live_fragments(key):
    t = script(key).split('\n'); pick = lambda s: [l for l in t if l.startswith(s)]
    pre = pick('ENV = ') + pick('def env(') + pick('lat = ') + pick('reg = ')
    i0 = next(i for i, l in enumerate(t) if l.startswith('def R(a)')); i1 = next(i for i, l in enumerate(t) if l.startswith('cx = '))
    frag = [l for l in t[i0:i1 + 1] if not l.startswith(('np.savez(', 'if os.path.isfile(SZ)'))]
    k = next(i for i, l in enumerate(frag) if l.startswith('SZ = ')); frag[k:k + 1] = REPLAY.strip('\n').split('\n')
    return '\n'.join(pre), '\n'.join(frag)
