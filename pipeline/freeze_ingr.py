# Packs a model scored by race/world/world_multi.py (heavy rain) or world_ingfreeze.py (snow) for the app: plain number tables only.  python freeze_ingr.py <in.joblib> <cat> <every|ing>
import sys, os, json, hashlib, joblib, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from plain_trees import pack
src, cat, kind = sys.argv[1:4]; M = joblib.load(src); assert M['cat'] == cat and M['lead'] == 1 and M['variant'].endswith('+ ' + kind); s = lambda b: b if isinstance(b, str) else b.model_to_string()
uses = [('ingr', [c for c in range(252) if c % 3 != 1])] + ([('multi', list(range(344)))] if kind == 'every' else []); mu, sd, lr = M['last']
O = dict(cat=cat, lead=1, variant=M['variant'], uses=uses, nf=sum(len(c) for _, c in uses), trees={'hA': pack(s(M['trees']['hA'])), 'hE': pack(s(M['trees']['hE'])), 'extra': pack(s(M['trees'][kind]))}, last=(mu, sd, lr.coef_[0], float(lr.intercept_[0])), cut=M['cut'])
f = f'models/ingr_{cat}1.joblib'; joblib.dump(O, f, compress=3); open(f + '.sha256', 'w').write(hashlib.sha256(open(f, 'rb').read()).hexdigest() + '  ' + os.path.basename(f) + chr(10)); print(f, os.path.getsize(f), 'cut-off', round(M['cut'], 4), 'inputs', O['nf'])
