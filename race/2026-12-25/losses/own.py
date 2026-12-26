import sys,os; os.chdir('/home/claude/wx_long'); sys.path.insert(0,'.'); TG,K=sys.argv[1],sys.argv[2]; sys.argv=['x',TG,K]
src=open('score_long.py').read().split("def csi(w, t)")[0]; exec(src)
import numpy as np; np.save(f'/home/claude/losses/own_{TG}_{K}.npy',VAR[best].astype(np.float32)); print(best,VAR[best].shape)
