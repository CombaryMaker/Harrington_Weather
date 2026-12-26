import numpy as np
from sklearn.metrics import roc_auc_score
def csi(a,t): h=(a&t).sum(); return h/max(h+(a&~t).sum()+(~a&t).sum(),1)
def cut(p,t): c=np.unique(np.quantile(p,np.linspace(.3,.9995,400))); return c[int(np.argmax([csi(p>=k,t) for k in c]))]
def metrics(date,y,yr,clim,P,opp,periods=(('2022-2024',2022,2024),('2025',2025,2025))):
    """P: dict name -> forecast. Same rows for all (finite everywhere). Warnings: cut-off from the earlier years in these rows."""
    ok=np.isfinite(opp)&np.all([np.isfinite(p) for p in P.values()],0); wk=date//7; rng=np.random.default_rng(0); out=[]
    def warn(p,m):
        h=u=0
        for Y in np.unique(yr[m]):
            V=ok&(yr<Y); T=m&(yr==Y)
            if y[V].sum()<30: continue
            a=p[T]>=cut(p[V],y[V]>0); h+=(a&(y[T]>0)).sum(); u+=(a|(y[T]>0)).sum()
        return h/max(u,1)
    for per,a,b in periods:
        m=ok&(yr>=a)&(yr<=b)
        if y[m].sum()<20: continue
        bs=lambda p:1-((p[m]-y[m])**2).sum()/((clim[m]-y[m])**2).sum(); u,iv=np.unique(wk[m],return_inverse=True); J=rng.integers(0,len(u),(1000,len(u))); eo=np.bincount(iv,(opp[m]-y[m])**2); r=dict(period=per,events=int(y[m].sum()),accuracy_opponent=round(bs(opp),4),ranking_opponent=round(roc_auc_score(y[m],opp[m]),4),warnings_opponent=round(warn(opp,m),4))
        for n,p in P.items(): e=np.bincount(iv,(p[m]-y[m])**2); r.update({f'accuracy_{n}':round(bs(p),4),f'ranking_{n}':round(roc_auc_score(y[m],p[m]),4),f'warnings_{n}':round(warn(p,m),4),f'ahead_{n}_pct':round(100*(e[J].sum(1)<eo[J].sum(1)).mean(),1)})
        out.append(r)
    return out
