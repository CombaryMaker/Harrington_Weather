# Packs a model scored by race/world/world_final.py for the app.  python freeze_final.py <in.joblib> <out key such as snow2>
import sys, os, hashlib, joblib; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from plain_trees import pack
M = joblib.load(sys.argv[1]); key = sys.argv[2]; assert key == f"{M['cat']}{M['lead']}"; M['trees'] = {k: pack(v) if isinstance(v, str) else v for k, v in M['trees'].items() if k in ('hA', 'hE', *M['extra'])}
f = f'models/world_{key}.joblib'; joblib.dump(M, f, compress=3); open(f + '.sha256', 'w').write(hashlib.sha256(open(f, 'rb').read()).hexdigest() + '  ' + os.path.basename(f) + chr(10)); print(f, os.path.getsize(f), M['extra'])
