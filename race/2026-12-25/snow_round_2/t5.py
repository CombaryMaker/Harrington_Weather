from eng import *; import gc
S=Pool([9,10,11,12,13],cols=58); le=[9,10,11,12]; LS=S.LS; t=time.time(); BASE={K:np.c_[tuple(ecx(S.D[K].E,q) for q in range(6))+(S.D[K].lc,)].astype(np.float32) for K in LS}
def go(n,extra,pe,pb=3,w=2.,tau=4.,rep=None):
    X={K:np.c_[(BASE if rep is None else rep)[K],extra(K)].astype(np.float32) for K in LS} if extra else (rep or BASE); nb=(BASE if rep is None else rep)[LS[0]].shape[1]; pen=np.r_[np.full(nb,pb),np.full(X[LS[0]].shape[1]-nb,pe)]; Z=S.scale(X); del X; gc.collect(); P=S.run(Z,pen,le,w,tau); S.show(n,P,le); print('     ',round(time.time()-t),'s',flush=True); return P
D=S.D; geo=lambda K:np.c_[ST.elev.values[D[K].si]/1000,ST.lat.values[D[K].si],ST.lon.values[D[K].si],np.cos((D[K].mon-1)/6*np.pi),np.sin((D[K].mon-1)/6*np.pi)]
reg=(np.digitize(ST.lat.values,[36,41])*3+np.digitize(ST.lon.values,[-105,-88]))
def L(K,*a):
    v=S.lag(K,*a); return D[K].E[:,:36] if v is None else v
B0=go('A base (sizes, w2 tau4 pen3)',None,0)
go('A + tilted fronts',lambda K:lg(D[K].E[:,50:58]),30)
go('A + multi-gradient',lambda K:D[K].E[:,36:50],30)
go('A + place, height, season',geo,30)
go('A + region (Sets) levels and strength',lambda K:np.c_[(reg[D[K].si][:,None]==np.arange(9)),(reg[D[K].si][:,None]==np.arange(9))*ecx(D[K].E,2)[:,:1]],30)
go('A + run 1 day earlier',lambda K:few(L(K,K+1),1),30)
go('A + evenings before/after pooled',lambda K:few((L(K,K-1,-1)+L(K,K+1,1))/2,1),30)
go('A + runs+evenings pooled',lambda K:few((D[K].E[:,:36]+L(K,K+1)+L(K,K-1,-1)+L(K,K+1,1))/4,2),30)
go('A + months strength',lambda K:np.c_[(D[K].mon[:,None]==np.array([10,11,12,1,2,3,4])),(D[K].mon[:,None]==np.array([10,11,12,1,2,3,4]))*ecx(D[K].E,1)[:,:1]],30)
