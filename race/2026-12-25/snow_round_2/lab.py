# Test bench for snow round 2. Michael Hugh Harrington. Patent Pending. Measured values only.
import numpy as np,pandas as pd,datetime as dt,os,csv,time
SEALED=2025; HERE='/home/claude/snowlab/'; ST=pd.read_csv('/home/claude/rrfs/stations.csv'); NS=len(ST)
lg=lambda p:np.log(np.clip(p,.004,.996)/(1-np.clip(p,.004,.996))).astype(np.float32); LG=lambda p:np.log(np.clip(p,1e-6,1-1e-6)/(1-np.clip(p,1e-6,1-1e-6))); sg=lambda x:1/(1+np.exp(-np.clip(x,-30,30)))
_z=np.load('/home/claude/wx_long/saved/snow_d5.npz'); _w=_z['yr']>=2016; T0=dt.date(2015,1,1).toordinal(); YG=np.full((4100,NS),-1,np.int8); CG=np.zeros((4100,NS),np.float32); YG[_z['date'][_w]-T0,_z['si'][_w]]=_z['y'][_w]; CG[_z['date'][_w]-T0,_z['si'][_w]]=_z['clim'][_w]
def cube(L,tag='2016'):
    q=np.load(HERE+f'f{L}_{tag}.npz'); return q['date'],q['F']
class Day:
    """one lead: rows, truth, and any station feature of ECMWF's run"""
    def __init__(s,K,final=False):
        s.K=K; d,F=cube(K)
        if final: d2,F2=cube(K,'2025'); d,F=np.r_[d,d2],np.concatenate([F,F2])
        assert final or max(dt.date.fromordinal(int(x)).year for x in d)<SEALED
        s.d=d; i,j=np.nonzero(YG[d-T0]>=0); s.i,s.si=i,j; s.date=d[i]; s.y=YG[s.date-T0,j].astype(np.float32); s.clim=CG[s.date-T0,j].astype(float); s.lc=np.log(s.clim+1e-4).astype(np.float32); s.F=F; s.yrs=np.array([dt.date.fromordinal(int(x)).year for x in d]); s.yr=s.yrs[i]; s.mon=np.array([dt.date.fromordinal(int(x)).month for x in d])[i]; s.E=F[i,j].astype(np.float32); s.wk=s.date//7
    def other(s,L,shift=0,tag='2016',final=False,cols=None):
        """same station, run of another lead for evening + shift; missing -> nan"""
        d,F=cube(L,tag)
        if final: d2,F2=cube(L,'2025'); d,F=np.r_[d,d2],np.concatenate([F,F2])
        m=np.full(4200,-1); m[d-T0]=np.arange(len(d)); ix=m[s.date+shift-T0]; g=ix>=0; cols=np.arange(F.shape[2]) if cols is None else np.asarray(cols); X=np.full((len(s.y),len(cols)),np.nan,np.float32); X[g]=F[ix[g],s.si[g]][:,cols]; return X
def fit(X,y,pen,off=None,it=30,w0=None):
    """logistic with its own penalty per column; Newton with the step halved until the fit improves. X has a constant first."""
    b=np.zeros(X.shape[1]) if w0 is None else w0.copy(); off=np.zeros(len(y)) if off is None else off; P=np.asarray(pen,float)
    if w0 is None and P[0]==0 and (off==0).all(): b[0]=LG(y.mean())
    loss=lambda f,b:float(np.logaddexp(0,f).sum()-(y*f).sum()+.5*(P*b*b).sum()); f=X@b+off; l=loss(f,b)
    for _ in range(it):
        p=sg(f); g=X.T@(y-p)-P*b; W=(p*(1-p)).astype(np.float32); H=((X*W[:,None]).T@X).astype(float); H[np.diag_indices_from(H)]+=P+1e-6; st=np.linalg.solve(H,g); a=1.
        while a>1e-4:
            b2=b+a*st; f2=X@b2+off; l2=loss(f2,b2)
            if l2<=l+1e-6: break
            a/=2
        done=l-l2<1e-3; b,f,l=b2,f2,l2
        if done: break
    return b
def std(X,V): X=np.nan_to_num(X); m,s=X[V].mean(0),X[V].std(0)+1e-6; return np.c_[np.ones(len(X),np.float32),((X-m)/s)].astype(np.float32)
def walk(X,D,years,pen=2.,off=None,back=99,yearsel=None):
    """each year from the years before it"""
    p=np.full(len(D.y),np.nan)
    for Y in years:
        V=(D.yr<Y)&(D.yr>=Y-back); T=D.yr==Y
        if V.sum()==0 or D.y[V].sum()<100: continue
        Z=std(X,V); pe=np.r_[0,np.broadcast_to(pen,X.shape[1])]; b=fit(Z[V],D.y[V],pe,None if off is None else off[V]); p[T]=sg(Z[T]@b+(0 if off is None else off[T]))
    return p
def ecx(E,q):   # what ECMWF says at one size: snow share, precip share, any precip, mean amount, temperature terms
    s,p,a,h,m,t=[E[:,6*k+q] for k in range(6)]; return np.column_stack([lg(s),lg(p),lg(a),m,t,np.abs(t),np.maximum(t,0)*lg(p)])
def opponent(D,years):
    X=np.c_[ecx(D.E,0),D.lc]; A,B=walk(X,D,years),walk(X,D,years,back=2); m=np.isfinite(A)&np.isfinite(B); return A if ((A[m]-D.y[m])**2).sum()<=((B[m]-D.y[m])**2).sum() else B
def gain(p,o,D,m): return 100*(1-((p[m]-D.y[m])**2).sum()/((o[m]-D.y[m])**2).sum())
def redraw(p,o,D,m,n=1000,seed=0):
    u,iv=np.unique(D.wk[m],return_inverse=True); f=lambda q:np.bincount(iv,(q[m]-D.y[m])**2); a,b=f(p),f(o); J=np.random.default_rng(seed).integers(0,len(u),(n,len(u))); return 100*(a[J].sum(1)<b[J].sum(1)).mean()
def note(trial,K,g,r,extra=''):
    f=HERE+'trials.csv'; new=not os.path.exists(f)
    with open(f,'a',newline='') as h:
        w=csv.writer(h); 
        if new: w.writerow(['time','trial','day','error_saved_vs_ECMWF_pct','ahead_pct_of_redraws','note'])
        w.writerow([time.strftime('%H:%M:%S'),trial,K,round(g,3),round(r,1),extra])
