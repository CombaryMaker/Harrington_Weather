# Harrington Weather - freezes the tilted-front steps of the one-day freezing-rain forecast (race/front/front_test.py), fitted on all years 2015-2025. In the race
# every year was forecast from earlier years only. Run once, by hand, in the race folder. Patent Pending.   Usage: python freeze_front.py ice <out.joblib>
import sys, os, joblib, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, '..', 'race', 'five')); t_, out = sys.argv[1], os.path.abspath(sys.argv[2])
src = open(os.path.join(H, '..', 'race', 'front', 'front_test.py')).read(); i = src.index("VAR = {'as raced"); j = src.index('# ---------- tilted fronts'); k = src.index('hf = grown('); src = src[:i] + src[j:k] + "hf, hb = grown(np.column_stack([base, FX])), grown(base)\n"
sys.argv = ['front_test.py', t_]; g = {'__name__': '__main__'}; exec(compile(src, 'race/front/front_test.py (steps)', 'exec'), g)
for k_ in ('H', 'A', 'M', 'MS', 'TA', 'z', 'PS'): g.pop(k_, None)
import gc; gc.collect()
X = np.nan_to_num(np.column_stack([g['cx'], g['RG'], g['hf'], g['hb']])); yr, ok = g['yr'], g['ok']; V = ok | (yr <= 2016); TF = np.column_stack([g['base'], g['FX']]); tf, tb = g['tree'](TF, V), g['tree'](g['base'], V); r, m, d = g['lr'](X, V & (yr >= 2020))
Z = X.copy(); Z[:, -2] = g['logit'](tf.predict_proba(TF)[:, 1]); Z[:, -1] = g['logit'](tb.predict_proba(g['base'])[:, 1]); w = yr == 2025
c = dict(day=np.array([str(g['days'][q]) for q in g['di'][w]]), sid=g['si'][w], p=r.predict_proba((Z[w] - m) / d)[:, 1].astype(np.float32))
joblib.dump({'cat': t_, 'front': tf, 'plain': tb, 'last': (m, d, r), 'nf': g['nf']}, out, compress=3); joblib.dump(c, out + '.check'); print(t_, 'columns', X.shape[1], 'rows', int(V.sum()), 'saved', out)
