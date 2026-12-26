# Lean engine: all days learned together (Multi-Line), any set of features, newer years can count more, small own adjustment per day.
from lab import *
from threadpoolctl import threadpool_limits
def few(E,q): s,p,a,h,m,t=[E[:,6*k+q] for k in range(6)]; return np.column_stack([lg(s),lg(p),m,t,np.maximum(t,0)*lg(p)])
class Pool:
    def __init__(s,LS,final=False,cols=58): 
        s.LS=LS; s.D={}
        for K in LS: D=Day(K,final); D.E=D.E[:,:cols].copy(); D.F=None; s.D[K]=D
        s.Y=range(2019,2026 if final else 2025); s.final=final; s.OP={K:opponent(s.D[K],s.Y) for K in LS}; s.av=set(LS)
    def lag(s,K,L,sh=0,n=36):
        if L not in s.av: return None
        X=s.D[K].other(L,sh,final=s.final,cols=np.arange(n)); b=np.isnan(X[:,0]); X[b]=s.D[K].E[b][:,:n]; return X
    def keep(s,k):
        """dry, warm, hopeless rows: one in five is kept and counts five times"""
        if not hasattr(s,'KP'): s.KP={}
        if k not in s.KP:
            d=s.D[k]; dull=(d.y==0)&(d.E[:,4]<.02)&(d.clim<.006); r=np.random.default_rng(k).random(len(d.y))<.2; s.KP[k]=np.where(dull,np.where(r,5.,0.),1.).astype(np.float32)
        return s.KP[k]
    def scale(s,XS):
        k0=[K for K in s.LS]; A=np.concatenate([np.nan_to_num(XS[K][s.D[K].yr<2022][::7]) for K in k0]); m,sd=A.mean(0),A.std(0)+1e-6; return {K:np.c_[np.ones(len(XS[K]),np.float32),(np.nan_to_num(XS[K])-m)/sd].astype(np.float32) for K in k0}
    def run(s,Z,pen,leads,width=2.,tau=99.,own=200,slope=200,years=None):
        out={}; P=np.r_[0,np.broadcast_to(pen,Z[s.LS[0]].shape[1]-1)].astype(float); w0={}
        for K in leads:
            D=s.D[K]; p=np.full(len(D.y),np.nan)
            for Yv in (years or s.Y):
                part=[]
                for k in s.LS:
                    d=s.D[k]; wl=np.exp(-abs(k-K)/width); 
                    if wl<.02: continue
                    V=np.nonzero(d.yr<Yv)[0]
                    if len(V)==0: continue
                    V=V[s.keep(k)[V]>0]; part.append((Z[k][V],d.y[V],(wl*s.keep(k)[V]*np.exp(-(Yv-1-d.yr[V])/tau)).astype(np.float32)))
                D_y=D.y[D.yr<Yv]
                if len(D_y)==0 or D_y.sum()<100: continue
                b=w0.get(Yv); b=np.r_[LG(D_y.mean()),np.zeros(len(P)-1)] if b is None else b.copy(); n=len(P)
                def pas(b,full=True):
                    lo=.5*(P*b*b).sum(); g=-P*b; H=np.zeros((n,n))
                    for x,y,w in part:
                        f=x@b; lo+=float((w*(np.logaddexp(0,f)-y*f)).sum())
                        if full: q=sg(f); g+=x.T@((y-q)*w); W=(q*(1-q)*w).astype(np.float32); H+=(x*W[:,None]).T@x
                    return lo,g,H
                l,g,H=pas(b)
                for _ in range(30):
                    H[np.diag_indices(n)]+=P+1e-6; st=np.linalg.solve(H,g); a=1.
                    while a>1e-3:
                        l2,_g,_h=pas(b+a*st,False)
                        if l2<=l+1e-6: break
                        a/=2
                    b=b+a*st; d_=l-l2; l,g,H=pas(b)
                    if d_<2e-3: break
                w0[Yv]=b; V,T=D.yr<Yv,D.yr==Yv; f=Z[K]@b; mu=f[V].mean(); c=fit(np.c_[np.ones(V.sum()),f[V]-mu].astype(np.float32),D.y[V],[own*0,slope],off=f[V]) if own is not None else (0,0); p[T]=sg(f[T]+c[0]+c[1]*(f[T]-mu))
            out[K]=p
        return out
    def show(s,n,P,leads,av=False):
        l=f'  {n:46s}'; G=[]
        for K in leads:
            D=s.D[K]; o=s.OP[K]; m=np.isfinite(o)&np.isfinite(P[K]); g,r=gain(P[K],o,D,m),redraw(P[K],o,D,m); G.append(g); l+=f' d{K} {g:+.2f}% {r:3.0f}%|'; note(n,K,g,r)
        print(l,f' mean {np.mean(G):+.3f}',flush=True); return np.mean(G)
