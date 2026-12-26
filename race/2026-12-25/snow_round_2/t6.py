from eng import *; import gc
S=Pool([9,10,11,12,13],cols=36); le=[9,10,11,12]; LS=S.LS; t=time.time(); D=S.D
def L(K,*a):
    v=S.lag(K,*a); return D[K].E[:,:36] if v is None else v
BASE={K:np.c_[tuple(ecx(D[K].E,q) for q in range(6))+(D[K].lc,few(L(K,K+1),1))].astype(np.float32) for K in LS}
def go(n,extra,pe,pb=3,w=2.,tau=4.,rep=None):
    B=rep or BASE; X={K:np.c_[B[K],extra(K)].astype(np.float32) if extra else B[K] for K in LS}; nb=B[LS[0]].shape[1]; pen=np.r_[np.full(nb,pb),np.full(X[LS[0]].shape[1]-nb,pe)]; Z=S.scale(X); del X; gc.collect(); P=S.run(Z,pen,le,w,tau); S.show(n,P,le); print('     ',round(time.time()-t),'s',flush=True); return P
go('B base (A + run 1 day earlier)',None,0)
go('B + run 2 days earlier',lambda K:few(L(K,K+2),1),10)
go('B + runs 2,3 days earlier, size 5',lambda K:np.c_[few(L(K,K+2),2),few(L(K,K+3),2)],10)
go('B with tau 2.5',None,0,tau=2.5)
go('B with tau 8, width 3',None,0,tau=8,w=3.)
go('B + run 1 day earlier at three sizes',lambda K:np.c_[few(L(K,K+1),0),few(L(K,K+1),2),few(L(K,K+1),4)],10)
