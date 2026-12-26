import numpy as np,datetime as dt
from sklearn.metrics import roc_auc_score
def go(name,P,y,day,bests,extra):
    wk=day//7; u,iv=np.unique(wk,return_inverse=True); rng=np.random.default_rng(0); J=rng.integers(0,len(u),(1000,len(u))); s=lambda p:np.bincount(iv,((p-y)**2).sum(1)); c=min((s(P[k]) for k in bests),key=lambda e:e.sum())
    print('==',name,len(day),'days',int(y.sum()),'events')
    for k,p in P.items(): e=s(p); print('  %-46s error %.2f, %+.2f%% better than best SPC, ahead %.1f%%, rank %.4f, chance %.4f%% happened %.4f%%'%(k[:46],e.sum(),100*(1-e.sum()/c.sum()),(e[J].sum(1)<c[J].sum(1)).mean()*100,roc_auc_score(y.ravel()>0,p.ravel()),p.mean()*100,y.mean()*100))
S=np.load('/home/claude/sev/base.npz',allow_pickle=True); days=S['days']; dd=np.array([int(x) if str(x).isdigit() and int(x)<1e6 else dt.date.fromisoformat(str(x)[:4]+'-'+str(x)[-4:-2]+'-'+str(x)[-2:]).toordinal() if len(str(x))==8 else dt.date.fromisoformat(str(x)[:10]).toordinal() for x in days])
z=np.load('/home/claude/sev/final_sigwind.npz'); d0=z['day']; ix=np.searchsorted(dd,d0); assert (dd[ix]==d0).all(); yr=np.array([dt.date.fromordinal(int(x)).year for x in d0]); P={k:z[k] for k in z.files if k!='day'}; m=(yr==2025)&np.isfinite(P['OURS_B_300_rounds']).all(1)
if 'rep' in S.files: m&=S['rep'][ix]>0 if S['rep'].dtype!=bool else S['rep'][ix]
P={k:v[m] for k,v in P.items()}; y=S['y_sigwind'][ix][m].astype(float); P['AVERAGE A+B']=(P['OURS_A_300_rounds']+P['OURS_B_300_rounds'])/2
go('75 mph wind 2025',P,y,d0[m],[k for k in P if '13_UTC' in k],0)
import os; os.chdir('/home/claude/torn'); T=np.load('final_sig.npz',allow_pickle=True); B=np.load('base.npz',allow_pickle=True); print({k:B[k].shape for k in B.files if B[k].ndim<3})
td=np.array([int(x) if int(x)<1e6 else dt.date(int(str(x)[:4]),int(str(x)[4:6]),int(str(x)[6:])).toordinal() for x in B['days']]) if not isinstance(B['days'][0],str) and str(B['days'][0]).isdigit() else np.array([dt.date.fromisoformat(str(x)[:10]).toordinal() if '-' in str(x) else dt.date(int(str(x)[:4]),int(str(x)[4:6]),int(str(x)[6:])).toordinal() for x in B['days']])
ids=T['ids']; nm=[str(x) for x in T['names']]; Q={n:T[f'P{i}'] for i,n in enumerate(nm)}; d=td[ids]; yy=np.array([dt.date.fromordinal(int(x)).year for x in d]); Y=B['sig'][ids].astype(float); print(nm)
A,B_,N=[Q[next(k for k in nm if k.startswith(s))] for s in ('OURS, version A','OURS, version B','Nadocast')]; Q['AVERAGE of A, B and our start (Nadocast)']=(A+B_+N)/3
ok=np.all([np.isfinite(v).all(1) for v in Q.values()],0)
for per in ((2023,2024),(2025,),(2023,2024,2025)): m=ok&np.isin(yy,per); go(f'EF2+ {per}',{k:v[m] for k,v in Q.items()},Y[m],d[m],[k for k in nm if 'SPC 13' in k],0)
