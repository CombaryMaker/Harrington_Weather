from lab import *; import sys
Y=range(2019,2025); LS=[int(x) for x in sys.argv[1].split(',')]
def few(E,q): s,p,a,h,m,t=[E[:,6*k+q] for k in range(6)]; return np.column_stack([lg(s),lg(p),m,t,np.maximum(t,0)*lg(p)])
for K in LS:
    t0=time.time(); D=Day(K); o=opponent(D,Y); m0=np.isfinite(o); print(f'== day {K}',flush=True); c36=np.arange(36); E=D.E[:,:36]; av={13:K+1<=13}
    R={}
    def nb(L,sh):
        if L>13 or L<9: return None
        X=D.other(L,sh,cols=c36); b=np.isnan(X[:,0]); X[b]=E[b]; return X
    R['run 1 day earlier']=nb(K+1,0); R['run 2 days earlier']=nb(K+2,0); R['evening before']=nb(K-1,-1); R['evening after']=nb(K+1,1)
    H={k:v for k,v in R.items() if v is not None}; T={}; base=np.c_[ecx(E,0),D.lc]
    for k,v in H.items(): T['+ '+k]=np.c_[base,few(v,1)]
    # pooled big ensembles: average the shares first, then few numbers (Multi-Line)
    P=lambda ks,w=None: np.average([E]+[H[k] for k in ks if k in H],axis=0,weights=w)
    lagk=['run 1 day earlier','run 2 days earlier']; sid=['evening before','evening after']
    for nm,ks in (('pooled runs',lagk),('pooled evenings',sid),('pooled runs and evenings',lagk+sid)):
        Q=P(ks); T[nm]=np.c_[ecx(Q,0),D.lc]; T['+ '+nm]=np.c_[base,few(Q,1)]; T['+ '+nm+', size 9']=np.c_[base,few(Q,3)]
    for n,X in T.items():
        for pen in (30,):
            p=walk(X.astype(np.float32),D,Y,pen); m=m0&np.isfinite(p); g,r=gain(p,o,D,m),redraw(p,o,D,m); a=(p+o)/2; print(f'  {n:38s} {g:+.2f}% {r:.0f}% | averaged with ECMWF {gain(a,o,D,m):+.2f}% {redraw(a,o,D,m):.0f}%',flush=True); note('t2 '+n,K,g,r)
    # best size-only with weaker learning noise: offset from ECMWF, small correction
    off=LG(np.where(np.isfinite(o),o,.5)); 
    print(round(time.time()-t0),'s')
