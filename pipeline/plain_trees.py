# Harrington Weather - decision trees kept as plain number tables, and a small reader for them (no outside package needed). Michael Hugh Harrington. Patent Pending.
import numpy as np
def pack(text):
    """a LightGBM model written as text -> number tables"""
    T = []
    for part in text.split('\nTree=')[1:]:
        k = dict(l.split('=', 1) for l in part.split('\n') if '=' in l); g = lambda n, t: np.array(k.get(n, '').split(), t)
        if int(k.get('num_cat', 0)): raise ValueError('category splits are not supported')
        T.append(dict(f=g('split_feature', np.int32), th=g('threshold', np.float64), dt=g('decision_type', np.int32), l=g('left_child', np.int32), r=g('right_child', np.int32), v=g('leaf_value', np.float64)))
    return T
def raw(T, X):
    X = np.asarray(X, np.float32); n = len(X); out = np.zeros(n); rows = np.arange(n)
    for t in T:
        if len(t['f']) == 0: out += t['v'][0]; continue
        node = np.zeros(n, np.int32); go = np.ones(n, bool)
        while go.any():
            r = rows[go]; k = node[r]; x = X[r, t['f'][k]].astype(np.float64); miss = (t['dt'][k] >> 2) & 3; dl = (t['dt'][k] & 2) > 0; nan = np.isnan(x); x = np.where(nan & (miss != 2), 0.0, x)
            left = np.where((miss == 2) & nan | (miss == 1) & (np.abs(x) <= 1e-35), dl, x <= t['th'][k]); node[r] = np.where(left, t['l'][k], t['r'][k]); go[r] = node[r] >= 0
        out += t['v'][~node]
    return out
def chance(T, X): return 1 / (1 + np.exp(-raw(T, X)))
