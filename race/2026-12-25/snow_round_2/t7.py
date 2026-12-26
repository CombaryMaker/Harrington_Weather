from eng import *; import gc,pickle
S=Pool([6,7,8,9,10,11,12,13],cols=36); le=[6,7,8,9,10,11,12]; LS=S.LS; t=time.time(); D=S.D
for K in le:
    o=S.OP[K]; m=np.isfinite(o); print(f'day {K}: events {int(D[K].y[m].sum())} ECMWF accuracy {1-((o[m]-D[K].y[m])**2).sum()/((D[K].clim[m]-D[K].y[m])**2).sum():.4f}',flush=True)
def L(K,*a):
    v=S.lag(K,*a); return D[K].E[:,:36] if v is None else v
def ladder(K): E1=L(K,K+1); return np.c_[few(E1,0),few(E1,1),few(E1,2),few(E1,4)]
BASE={K:np.c_[tuple(ecx(D[K].E,q) for q in range(6))+(D[K].lc,ladder(K))].astype(np.float32) for K in LS}
GC={}
def gefs(K,back=0):
    """NOAA's ensemble, same evening, run of the same day (or a day before); zero where it does not exist"""
    d=D[K].d; A=np.full((len(d),NS,20),np.nan,np.float32)
    for i,x in enumerate(d):
        f=f'/home/claude/world/gefs/{dt.date.fromordinal(int(x))-dt.timedelta(days=K-1+back):%Y%m%d}.npy'
        if K+back<=16:
            if f not in GC: GC[f]=np.load(f) if os.path.exists(f) else None
            if GC[f] is not None: A[i]=GC[f][K+back-1].reshape(20,NS).T
    X=A[D[K].i,D[K].si]; a=np.log1p(np.maximum(X[:,:4],0)); T=X[:,4:8]-273.15; c=lg(X[:,8:12]); return np.c_[a[:,1],a[:,2],T[:,1],np.abs(T[:,1]),np.maximum(T[:,1],0)*a[:,1],c[:,1],c[:,2],np.log1p(np.maximum(X[:,13],0)),X[:,17]]
def center(XX):   # put the missing years at the average of the present ones, so they say nothing
    A=np.concatenate([XX[K] for K in LS]); m,s=np.nanmean(A,0),np.nanstd(A,0)+1e-6; return {K:np.nan_to_num((XX[K]-m)/s) for K in LS}
def go(n,extra,pe,pb=3,w=2.,tau=4.,keep=False):
    X={K:np.c_[BASE[K],extra[K]].astype(np.float32) if extra else BASE[K] for K in LS}; nb=BASE[LS[0]].shape[1]; pen=np.r_[np.full(nb,pb),np.full(X[LS[0]].shape[1]-nb,pe)]; Z=S.scale(X); del X; gc.collect(); P=S.run(Z,pen,le,w,tau); S.show(n,P,le); print('     ',round(time.time()-t),'s',flush=True)
    pickle.dump(P,open(HERE+'P_'+''.join(c if c.isalnum() else '_' for c in n)[:50]+'.pkl','wb')); return P
if __name__=='__main__':
    print('rows kept for fitting',{K:round(float((S.keep(K)>0).mean()),2) for K in LS},flush=True)
    go('C base (sizes + ladder), days 6-12',None,0)
    G=center({K:gefs(K) for K in LS}); go("C + NOAA's ensemble",G,10)
    G1=center({K:gefs(K,1) for K in LS}); G2={K:np.c_[G[K],G1[K]] for K in LS}; go("C + NOAA's ensemble, two runs",G2,10)
