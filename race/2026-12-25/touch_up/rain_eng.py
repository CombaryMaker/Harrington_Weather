# Heavy rain, 9 to 14 days: the snow engine carried over. Michael Hugh Harrington. Patent Pending. Measured values only. Usage: python3 rain_eng.py search|final
import sys; sys.path.insert(0,'/home/claude/snowlab'); import lab,eng,pickle,gc; from eng import *
FINAL=sys.argv[1]=='final'; HERE='/home/claude/touch/'; lab.HERE=HERE; T0=lab.T0; W='/home/claude/world/'
z=np.load('/home/claude/wx_long/saved/rain_d5.npz'); w=(z['yr']>=2016); YG=np.full((4200,NS),-1,np.int8); CG=np.zeros((4200,NS),np.float32); YG[z['date'][w]-T0,z['si'][w]]=z['y'][w]; CG[z['date'][w]-T0,z['si'][w]]=z['clim'][w]
O_=(np.array([5,2,0,None,4,5,6],object)); IDX=np.array([7*q+k for k in (2,1,0,4,5) for q in range(6)])     # 12.7 mm, 2.5 mm, 0.25 mm shares, mean, 90th percentile; six sizes each
def cube(L,tag='2016'):
    q=np.load(W+f'lfeat_{L}.npz'); yy=np.array([dt.date.fromordinal(int(x)).year for x in q['date']]); m=yy<2025 if tag=='2016' else yy==2025; return q['date'][m],q['F'][m][:,:,IDX]
for m_ in (lab,eng): m_.cube=cube; m_.YG=YG; m_.CG=CG
def ecr(E,q): h,p,a,m,t=[E[:,6*k+q] for k in range(5)]; return np.column_stack([lg(h),lg(p),lg(a),m,t])
lab.ecx=ecr; eng.ecx=ecr
S=Pool([9,10,11,12,13,14],FINAL,cols=30); LS=S.LS; le=[9,10,11,12,13,14]; D=S.D; t0=time.time()
for K in le: o=S.OP[K]; m=np.isfinite(o); print(f'day {K}: evenings {len(np.unique(D[K].date[m]))} events {int(D[K].y[m].sum())} ECMWF accuracy {1-((o[m]-D[K].y[m])**2).sum()/((D[K].clim[m]-D[K].y[m])**2).sum():.4f}',flush=True)
def L(K,*a):
    v=S.lag(K,*a,n=30); return D[K].E[:,:30] if v is None else v
def fewr(E,q): h,p,a,m,t=[E[:,6*k+q] for k in range(5)]; return np.column_stack([lg(h),lg(p),m])
BASE={K:np.c_[tuple(ecr(D[K].E,q) for q in range(6))+(D[K].lc,)+tuple(fewr(L(K,K+1),q) for q in (0,1,2,4))].astype(np.float32) for K in LS}; SIZ={K:BASE[K][:,:31] for K in LS}
GC={}
def gefs(K):
    d=D[K].d; A=np.full((len(d),NS,20),np.nan,np.float32)
    for i,x in enumerate(d):
        f=W+f'gefs/{dt.date.fromordinal(int(x))-dt.timedelta(days=K-1):%Y%m%d}.npy'
        if f not in GC: GC[f]=np.load(f) if os.path.exists(f) else None
        if GC[f] is not None: A[i]=GC[f][K-1].reshape(20,NS).T
    X=A[D[K].i,D[K].si]; a=np.log1p(np.maximum(X[:,:4],0)); return np.c_[a,np.log1p(np.maximum(X[:,12:16],0)),X[:,5]-273.15]
def center(XX): A=np.concatenate([XX[K][D[K].yr<2025] for K in LS]); m,s=np.nanmean(A,0),np.nanstd(A,0)+1e-6; return {K:np.nan_to_num((XX[K]-m)/s) for K in LS}
def go(n,B,extra=None,pe=10,pb=3,w=2.,tau=4.,years=None):
    X={K:np.c_[B[K],extra[K]].astype(np.float32) if extra else B[K] for K in LS}; nb=B[LS[0]].shape[1]; pen=np.r_[np.full(nb,pb),np.full(X[LS[0]].shape[1]-nb,pe)].astype(float); Z=S.scale(X); del X; gc.collect(); P=S.run(Z,pen,le,w,tau,years=years); 
    if not FINAL: S.show(n,P,le); pickle.dump(P,open(HERE+'R_'+''.join(c if c.isalnum() else '_' for c in n)[:40]+'.pkl','wb')); print('     ',round(time.time()-t0),'s',flush=True)
    return P
def memory(K,PC,last,tauS=4.):
    out=np.zeros((len(D[K].y),2),np.float32)
    for Yv in range(2020,last+1):
        o,e=np.zeros(NS),np.zeros(NS); end=dt.date(Yv-1,12,16).toordinal()
        for k in le: m=np.isfinite(PC[k])&(D[k].date<=end); o+=np.bincount(D[k].si[m],D[k].y[m],NS)/len(le); e+=np.bincount(D[k].si[m],PC[k][m],NS)/len(le)
        a=np.log((o+tauS)/(e+tauS)); w=D[K].yr==Yv; out[w,0]=a[D[K].si[w]]; out[w,1]=out[w,0]*lg(D[K].E[w,1])
    return out
mix=lambda A,B:{K:sg((LG(A[K])+LG(B[K]))/2) for K in le}
if __name__=='__main__' and not FINAL:
    S.KP={K:np.ones(len(D[K].y),np.float32) for K in LS} if False else {}
    for k in LS: d=D[k]; dull=(d.y==0)&(d.E[:,10]<.05)&(d.clim<.006); r=np.random.default_rng(k).random(len(d.y))<.2; S.KP[k]=np.where(dull,np.where(r,5.,0.),1.).astype(np.float32)
    print('kept',{k:round(float((S.KP[k]>0).mean()),2) for k in LS})
    P0=go('sizes only',SIZ); PC=go('sizes + ladder',BASE); M={K:memory(K,PC,2024) for K in LS}; A=go('sizes + ladder + station memory',BASE,M); G=center({K:gefs(K) for K in LS}); B=go("sizes + ladder + memory + NOAA",BASE,{K:np.c_[M[K],G[K]] for K in LS}); S.show('average of the last two',mix(A,B),le)
    Ms={K:memory(K,P0,2024) for K in LS}; A2=go('sizes + station memory, no ladder',SIZ,Ms); go('sizes + ladder + memory, penalty 30',BASE,M,pb=30,pe=30)
