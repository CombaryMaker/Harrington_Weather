# Usage: python3 nb45.py cold|heat|humid 4|5   (run in wx_long; rules in RULES-LOSSES-2026-12-25.txt)
import sys; sys.path.insert(0,'/home/claude/wx_long'); import os; os.chdir('/home/claude/wx_long')
import numpy as np, guidlib, csv
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
TG,K=sys.argv[1],int(sys.argv[2]); c_=np.column_stack
def logit(p): p=np.clip(p,1e-6,1-1e-6); return np.log(p/(1-p))
z=np.load(f'fin/{TG}_d{K}.npz'); date,si,y,yr,clim=z['date'],z['si'],z['y'].astype(bool),z['yr'],z['clim']; use=z['use'].astype(bool); sv=np.load(f'saved/{TG}_d{K}.npz')
assert (sv['date']==date).all() and (sv['si']==si).all()
okN,XN,rawN=guidlib.feats(TG,'NBE',K,date,si); okP,XP,_=guidlib.feats(TG,'NBE',K+1,date,si); okM,XM,_=guidlib.feats(TG,'MEX',K,date,si)
def fit(X,V): mu,sd=X[V].mean(0),X[V].std(0)+1e-6; return LogisticRegression(C=.5,max_iter=3000).fit((X[V]-mu)/sd,y[V]).predict_proba((X-mu)/sd)[:,1]
def csi(w,t): h=(w&t).sum(); return h/max(h+(w&~t).sum()+(~w&t).sum(),1)
def yearly(X,ok):
    p,w=np.full(len(y),np.nan),np.zeros(len(y),bool)
    for Y in range(2022,2026):
        V=ok&(yr<Y)&(yr>=max(Y-2,2021)); T=yr==Y; f=fit(X,V); q=f[V]; c=np.unique(np.quantile(q,np.linspace(.5,.9999,500))); th=c[int(np.argmax([csi(q>=a,y[V]) for a in c]))]; p[T]=f[T]; w[T]=f[T]>=th
    return p,w
# our own forecast as it was made: 'best' is the yearly re-tuned chance (2022 on); before that the base sizes. Use the size chances (4) and, where the ladder + memory exists, its saved pieces.
P=[logit(sv[f'p{q}']) for q in range(4)]; lc=np.log(clim+1e-4)
own=c_(P+[P[q]-P[q+1] for q in range(3)]+[lc])
ex=np.load(f'/home/claude/losses/own_{TG}_{K}.npy') if os.path.exists(f'/home/claude/losses/own_{TG}_{K}.npy') else None
if ex is not None: own=ex
ok=okN&okP&okM&use; print(TG,K,'rows',int((ok&(yr>=2022)).sum()),'events',int(y[ok&(yr>=2022)].sum()),'own columns',own.shape[1],'| share of Blend evenings kept %.3f'%((ok&(yr>=2022)).sum()/(okN&use&(yr>=2022)).sum()))
M={'NOAA National Blend, re-tuned':yearly(XN,ok),'NOAA National Blend, as issued':(rawN.astype(float),rawN),'Ours, 23 December':yearly(own,ok),'CONTROL guidance alone':yearly(c_([XP,XM]),ok),'Ours, version A':yearly(c_([own,XM]),ok),'Ours, version B':yearly(c_([own,XP,XM]),ok)}
rng=np.random.default_rng(0); out=[]
np.savez_compressed(f'/home/claude/losses/pred_{TG}_{K}.npz',date=date[ok],si=si[ok],y=y[ok],yr=yr[ok],clim=clim[ok],blend=M['NOAA National Blend, re-tuned'][0][ok],A=M['Ours, version A'][0][ok],B=M['Ours, version B'][0][ok])
for per,T in (('2022-2024',ok&(yr>=2022)&(yr<=2024)),('2025',ok&(yr==2025))):
    wk=date[T]//7; u,iv=np.unique(wk,return_inverse=True); J=rng.integers(0,len(u),(1000,len(u))); C=np.bincount(iv,(clim[T]-y[T])**2); S={}
    for n,(p,w) in M.items(): S[n]=np.bincount(iv,(p[T]-y[T])**2)
    N=S['NOAA National Blend, re-tuned']; G=S['CONTROL guidance alone']
    for n,(p,w) in M.items():
        a=1-S[n].sum()/C.sum(); r=(TG,K,per,n,round(a,4),round(roc_auc_score(y[T],p[T]),4),round(csi(w[T],y[T]),4),round((S[n][J].sum(1)<N[J].sum(1)).mean()*100,1),round((S[n][J].sum(1)<G[J].sum(1)).mean()*100,1)); out.append(r); print('  %-10s %-32s acc %.4f rank %.4f warn %.4f | ahead of Blend %5.1f%% | of control %5.1f%%'%(per,n,*r[4:]))
csv.writer(open(f'/home/claude/losses/score_{TG}_{K}.csv','w')).writerows([('type','day','period','method','accuracy','ranking','warnings','pct_ahead_blend','pct_ahead_control')]+out)
