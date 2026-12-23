# Harrington Weather - freezes the newer last steps of a one-day station forecast: neighbours, station memory and the tree model, fitted on all years
# 2015-2025 (the race of these steps is race/five/improve1.py, where every year was forecast from earlier years only). Run once, by hand, in the race
# folder. Patent Pending.   Usage: python freeze_mem5.py <cold> <out.joblib>
import sys, os, joblib, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'race', 'five'))
t_, out = sys.argv[1], os.path.abspath(sys.argv[2]); src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'race', 'five', 'improve1.py')).read()
src = src[:src.index('def yearly(X, use, first=2017)')]; sys.argv = ['improve1.py', t_]; g = {'__name__': '__main__'}; exec(compile(src, 'race/five/improve1.py (steps)', 'exec'), g)
X = g['VAR']['neighbours + memory + tree, all']; yr, y, ok = g['yr'], g['y'], g['ok']; T = np.column_stack([g['base'], g['mem']]).astype(np.float32); V = ok | (yr <= 2016)
tree = g['tree'](T, V); r, m, d = g['lr'](X, V & (yr >= 2020)); hm = g['logit'](tree.predict_proba(T)[:, 1]); nmem = g['mem'].shape[1]; Z = X.copy(); Z[:, g['cx'].shape[1] + g['RG'].shape[1]] = hm; w = yr == 2025
c = dict(day=np.array([str(g['days'][i]) for i in g['di'][w]]), sid=g['si'][w], p=r.predict_proba((Z[w] - m) / d)[:, 1].astype(np.float32), mem=g['mem'][w].astype(np.float32), s=g['s'][w])
joblib.dump({'cat': t_, 'tree': tree, 'last': (m, d, r), 'nmem': nmem, 'elev': g['ST'].elev.values}, out, compress=3); joblib.dump(c, out + '.check'); print(t_, 'columns', X.shape[1], 'rows', int(V.sum()), 'saved', out)
