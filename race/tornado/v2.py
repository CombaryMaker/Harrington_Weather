from ideas import *; from lib import *; import os, sys; t0 = time.time()
z = np.load('f_dev.npz'); ids, live, XN, XS = (z[k] for k in ('ids', 'live', 'XN', 'XS')); h = np.load('f_dev_h.npz'); XH, have = h['XH'], h['have']; XI = np.concatenate([ideas(a)[l] if k else np.full((l.sum(), 59), np.nan, np.float32) for a, l, k in zip(ids, live, have)]); np.save('f_dev_i.npy', XI); print('ideas', XI.shape, round(time.time() - t0), 's', flush=True)
W = np.isin(yr[ids], (2023, 2024)); N_ = B['nado'][ids, 1] / 100
def rep(nm, P, C, s): print(f'{nm:34s}', np.round(score(P, C, s, W), 4), [round(float(score(P, C, s, yr[ids] == q)[0]), 4) for q in (2023, 2024)], round(time.time() - t0), 's', flush=True)
P2 = {**PAR, 'learning_rate': .04, 'max_bin': 63}; import lib; lib.PAR.update(P2)
G = {'rotation': [XN, XH], 'rotation + a neighbours': [XN, XH, XI[:, :32]], 'rotation + b globe': [XN, XH, XI[:, 32:39]], 'rotation + c layers, angles': [XN, XH, XI[:, 39:49]], 'rotation + d storm portions': [XN, XH, XI[:, 49:59]], 'rotation + all ideas': [XN, XH, XI]}
for nm, X in G.items():
    s = Race(ids, live, np.concatenate(X, 1)); P, C = s.walk((2023, 2024), 100); rep(nm, P, C, s); np.savez('v2_' + nm.replace(' ', '_').replace(',', '') + '.npz', P=P, C=C)
