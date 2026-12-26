from lab import *; import sys
Y=range(2019,2025); LS=[9,10,11,12,13]; DD={}; 
for K in LS: D=Day(K); D.E=D.E[:,:58].copy(); D.F=None; DD[K]=D
def few(E,q): s,p,a,h,m,t=[E[:,6*k+q] for k in range(6)]; return np.column_stack([lg(s),lg(p),m,t,np.maximum(t,0)*lg(p)])
def lagx(D,L,sh=0):
    if L>13 or L<9: return None
    X=D.other(L,sh,cols=np.arange(36)); b=np.isnan(X[:,0]); X[b]=D.E[b][:,:36]; return X
OP={K:opponent(DD[K],Y) for K in LS}
def rows(sets,K): return sets[K]
def pooled(XS,pen,leads,width=2.,extra=None):
    """Multi-Line: learned on neighbouring days together, nearer days count more; then a two-number adjustment (level, strength) for each day"""
    out={}
    for K in leads:
        D=DD[K]; p=np.full(len(D.y),np.nan)
        for Yv in Y:
            Xs,ys,ws=[],[],[]
            for k in LS:
                V=DD[k].yr<Yv; Xs.append(XS[k][V]); ys.append(DD[k].y[V]); ws.append(np.full(V.sum(),np.exp(-abs(k-K)/width)))
            X=np.nan_to_num(np.concatenate(Xs)); y=np.concatenate(ys); w=np.concatenate(ws).astype(np.float32); m=(X*w[:,None]).sum(0)/w.sum(); s=X.std(0)+1e-6; Z=np.c_[np.ones(len(X),np.float32),(X-m)/s].astype(np.float32); P=np.r_[0,np.full(X.shape[1],pen)]; b=np.zeros(Z.shape[1]); b[0]=LG(y.mean())
            for _ in range(10):
                q=sg(Z@b); g=Z.T@((y-q)*w)-P*b; W=(q*(1-q)*w).astype(np.float32); H=((Z*W[:,None]).T@Z).astype(float); H[np.diag_indices_from(H)]+=P+1e-6; st=np.linalg.solve(H,g); b+=st
                if np.abs(st).max()<1e-4: break
            f=lambda X_:np.c_[np.ones(len(X_),np.float32),(np.nan_to_num(X_)-m)/s].astype(np.float32)@b
            V,T=D.yr<Yv,D.yr==Yv; fv=f(XS[K][V]); c=fit(np.c_[np.ones(len(fv)),fv-fv.mean()].astype(np.float32),D.y[V],[0,200],off=fv); p[T]=sg(f(XS[K][T])*1+c[0]+c[1]*(f(XS[K][T])-fv.mean()))
        out[K]=p
    return out
def show(n,P,leads):
    l=f'  {n:42s}'; G=[]
    for K in leads:
        D=DD[K]; o=OP[K]; m=np.isfinite(o)&np.isfinite(P[K]); g,r=gain(P[K],o,D,m),redraw(P[K],o,D,m); G.append(g); l+=f' d{K} {g:+.2f}% {r:3.0f}% |'; note('t3 '+n,K,g,r)
    print(l,f' mean {np.mean(G):+.3f}',flush=True)
if __name__=='__main__':
    le=[9,10,11,12]; B={k:np.c_[ecx(DD[k].E,0),DD[k].lc].astype(np.float32) for k in LS}; S={k:np.c_[tuple(ecx(DD[k].E,q) for q in range(6))+(DD[k].lc,)].astype(np.float32) for k in LS}; 
    L1={k:lagx(DD[k],k+1) for k in LS}; L2={k:lagx(DD[k],k+2) for k in LS}; A1={k:lagx(DD[k],k+1,1) for k in LS}; B1={k:lagx(DD[k],k-1,-1) for k in LS}
    def mean(k,*M): return np.mean([DD[k].E[:,:36]]+[m[k] for m in M if m[k] is not None],0)
    G={k:np.c_[S[k],few(mean(k,L1,L2),1),few(mean(k,L1,L2,A1,B1),2)].astype(np.float32) for k in LS}
    show('own day only, ECMWF point',{K:walk(B[K],DD[K],Y,2) for K in le},le)
    show('own day only, ECMWF point, penalty 0.3',{K:walk(B[K],DD[K],Y,.3) for K in le},le)
    show('sizes, penalty 3',{K:walk(S[K],DD[K],Y,3) for K in le},le)
    for w in (1.,3.): show(f'multi-line, ECMWF point, width {w}',pooled(B,3,le,w),le); show(f'multi-line, sizes, width {w}',pooled(S,10,le,w),le); show(f'multi-line, sizes+runs+evenings, width {w}',pooled(G,10,le,w),le)
    show('multi-line, all, width 3, penalty 60',pooled(G,60,le,3.),le)
