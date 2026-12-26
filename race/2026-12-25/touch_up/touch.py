# FINAL TOUCH-UP: station memory and its relatives on top of each race's present best forecast. Rules: RULES-TOUCH-UP.txt. Michael Hugh Harrington. Patent Pending. Measured values only.
import sys; sys.path.insert(0,'/home/claude/snowlab')
import numpy as np,pandas as pd,datetime as dt,os,csv,time
from sklearn.metrics import roc_auc_score
from lab import fit,sg,LG
H='/home/claude/'; ST=pd.read_csv(H+'rrfs/stations.csv'); NS=len(ST); T0=dt.date(2015,1,1).toordinal(); ND=4040; OUT=H+'touch/'
la,lo=np.radians(ST.lat.values),np.radians(ST.lon.values); DM=3959*2*np.arcsin(np.sqrt(np.clip(np.sin((la[:,None]-la)/2)**2+np.cos(la[:,None])*np.cos(la)*np.sin((lo[:,None]-lo)/2)**2,0,1))); NB=((DM>0)&(DM<=130)).astype(np.float32)
def grids(date,si,y,p,c):
    """running sums by station of what happened, what we said and the long-term average; index d holds everything up to and including evening d"""
    O,E,C=(np.zeros((ND,NS),np.float32) for _ in range(3)); m=np.isfinite(p)&(date-T0>=0)&(date-T0<ND); i=date[m]-T0; O[i,si[m]]=y[m]; E[i,si[m]]=p[m]; C[i,si[m]]=c[m]; g={'O':O.cumsum(0),'E':E.cumsum(0)}
    for nm,tau,(a_,b_) in (('45',45.,(O,E)),('3y',1095.,(O,C))):
        f=np.exp(-1/tau); x=np.zeros(NS); z=np.zeros(NS); X=np.zeros((ND,NS),np.float32); Z=X.copy()
        for d in range(ND): x=x*f+a_[d]; z=z*f+b_[d]; X[d],Z[d]=x,z
        g['a'+nm],g['b'+nm]=X,Z
    g['nO'],g['nE']=g['O']@NB.T,g['E']@NB.T; return g
def feats(g,date,si,K,ml=None,tau=4.):
    j=date-K-T0; ok=j>=0; j=np.clip(j,0,ND-1); r=lambda a,b,t=tau:np.where(ok,np.log((a[j,si]+t)/(b[j,si]+t)),0).astype(np.float32)
    F={'memory':r(g['O'],g['E']),'recent':r(g['a45'],g['b45'],1.),'neighbours':r(g['nO'],g['nE']),'climate':r(g['a3y'],g['b3y'])}
    if ml is not None: F['multi-line']=r(ml[0],ml[1])
    return F
def csi(a,t): h=(a&t).sum(); return h/max(h+(a&~t).sum()+(~a&t).sum(),1)
def cut(p,t): c=np.unique(np.quantile(p,np.linspace(.3,.9995,400))); return c[int(np.argmax([csi(p>=k,t) for k in c]))]
def race(name,K,opp_name,date,si,y,yr,clim,best,opp,g,ml=None,ladder=None,first=2022):
    y=y.astype(np.float32); ok=np.isfinite(best)&(yr>=first); F=feats(g,date,si,K,ml)
    if ladder is not None: F['ladder']=np.where(np.isfinite(ladder),LG(ladder)-LG(np.where(np.isfinite(best),best,.5)),0).astype(np.float32)
    order=[k for k in ('memory','recent','multi-line','neighbours','climate','ladder') if k in F]; cand={' + '.join(order[:n]):order[:n] for n in range(1,len(order)+1)}; off=LG(np.where(ok,best,.5)); P={}
    for nm,ks in cand.items():
        X=np.column_stack([F[k] for k in ks]); p=best.copy()
        for Y in range(first+1,2026):
            V,T=ok&(yr<Y),ok&(yr==Y)
            if not T.any() or y[V].sum()<60: continue
            m,s=X[V].mean(0),X[V].std(0)+1e-6; Z=np.c_[np.ones(len(X),np.float32),(X-m)/s].astype(np.float32); b=fit(Z[V],y[V],np.r_[0,np.full(X.shape[1],10.)],off[V]); p[T]=sg(Z[T]@b+off[T])
        P[nm]=p
    wk=date//7; rng=np.random.default_rng(0)
    def cmp(a,b,m):
        u,iv=np.unique(wk[m],return_inverse=True); ea,eb=np.bincount(iv,(a[m]-y[m])**2),np.bincount(iv,(b[m]-y[m])**2); J=rng.integers(0,len(u),(1000,len(u))); return 100*(1-ea.sum()/eb.sum()),100*(ea[J].sum(1)<eb[J].sum(1)).mean()
    ch=ok&(yr>=first+1)&(yr<=2024); sc={nm:cmp(p,best,ch) for nm,p in P.items()}; top=max(sc,key=lambda k:sc[k][0]); pick=top if sc[top][0]>0 and sc[top][1]>=80 else None; new=P[pick] if pick else best
    f25=ok&(yr==2025); g25=cmp(new,best,f25) if pick else (0.,50.); adopted=bool(pick) and g25[0]>=0; use=new if adopted else best
    bs=lambda p,m:1-((p[m]-y[m])**2).sum()/((clim[m]-y[m])**2).sum(); rows=[]
    def warn(p,m):
        h=u=0
        for Y in np.unique(yr[m]):
            V=ok&(yr<Y)&np.isfinite(p); T=m&(yr==Y)
            if y[V].sum()<30: continue
            a=p[T]>=cut(p[V],y[V]>0); h+=(a&(y[T]>0)).sum(); u+=(a|(y[T]>0)).sum()
        return h/max(u,1)
    hasopp=opp is not None
    for per,m in (('2022-2024',ok&(yr<=2024)),('2025',f25)):
        if hasopp: m=m&np.isfinite(opp)
        if y[m].sum()<20: continue
        r=dict(weather=name,day=K,period=per,events=int(y[m].sum()),method_tried=top,gain_2023_24_pct=round(sc[top][0],3),ahead_of_old_2023_24_pct=round(sc[top][1],1),picked=pick or 'none: present version kept',gain_2025_pct=round(g25[0],3),ahead_of_old_2025_pct=round(g25[1],1),adopted=adopted,accuracy_before=round(bs(best,m),4),accuracy_after=round(bs(use,m),4),ranking_before=round(roc_auc_score(y[m],best[m]),4),ranking_after=round(roc_auc_score(y[m],use[m]),4),warnings_before=round(warn(best,m),4),warnings_after=round(warn(use,m),4),opponent=opp_name or '')
        if hasopp: a,b=cmp(best,opp,m),cmp(use,opp,m); r.update(accuracy_opponent=round(bs(opp,m),4),ranking_opponent=round(roc_auc_score(y[m],opp[m]),4),warnings_opponent=round(warn(opp,m),4),ahead_of_opponent_before_pct=round(a[1],1),ahead_of_opponent_after_pct=round(b[1],1))
        rows.append(r)
    np.savez_compressed(OUT+f'forecasts_{name.replace(" ","_")}_{K}.npz',date=date[ok],si=si[ok],y=y[ok],yr=yr[ok],clim=clim[ok].astype(np.float32),before=best[ok].astype(np.float32),after=use[ok].astype(np.float32),tried=new[ok].astype(np.float32),**({'opponent':opp[ok].astype(np.float32)} if hasopp else {}),**{'feature_'+k.replace('-','_'):v[ok] for k,v in F.items()})
    l=rows[-1] if rows else {}; print(f"{name:14s} d{K:2d} | tried: {top:55s} 2023-24 {sc[top][0]:+.2f}% ({sc[top][1]:.0f}%) | 2025 {g25[0]:+.2f}% ({g25[1]:.0f}%) | {'ADOPTED' if adopted else 'kept old'} | "+' ; '.join(f"{r['period']} {r['accuracy_before']:.4f}>{r['accuracy_after']:.4f}"+(f" opp {r['accuracy_opponent']:.4f} ahead {r['ahead_of_opponent_before_pct']:.0f}>{r['ahead_of_opponent_after_pct']:.0f}%" if hasopp else '') for r in rows),flush=True)
    return rows
def base(f):
    z=np.load(H+f); p=sg(np.mean([LG(z[f'p{q}']) for q in range(4)],0)); return z['date'],z['si'],z['y'].astype(np.float32),p,z['clim'].astype(np.float32)
if __name__=='__main__':
    R=[]; fam=sys.argv[1]
    if fam in ('snow','rain'):
        t=fam; BF={1:f'reltest/saved/{t}_day1.npz',2:f'reltest/saved/{t}_day2.npz',3:f'reltest/saved/{t}_day3.npz',4:f'wx_long/saved/{t}_d4.npz',5:f'wx_long/saved/{t}_d5.npz'}
        RF={1:'world/scores_ingfreeze/snow_1.npz' if t=='snow' else 'world/scores_multi/rain_1.npz',2:'world/scores_final/snow_2.npz' if t=='snow' else 'world/scores_grow25/rain_2.npz',3:f'world/scores_final/{t}_3.npz',4:f'world/scores_final/{t}_4.npz',5:f'world/scores_final/{t}_5.npz'}
        G={K:grids(*base(BF[K])) for K in BF}; ml=(sum(G[K]['O'] for K in G)/5,sum(G[K]['E'] for K in G)/5); Z={K:np.load(H+RF[K]) for K in RF}
        for K in (1,2,3,4,5):
            z=Z[K]; lad=None
            if K<5: n=Z[K+1]; a=n['date'].astype(np.int64)*1000+n['si']; o=np.argsort(a); k_=z['date'].astype(np.int64)*1000+z['si']; i=np.clip(np.searchsorted(a[o],k_),0,len(a)-1); lad=np.where(a[o][i]==k_,n['best'][o][i],np.nan)
            R+=race({'snow':'Snow','rain':'Heavy rain'}[t],K,'ECMWF',z['date'],z['si'],z['y'],z['yr'],z['clim'].astype(float),z['best'].astype(float),z['ec'].astype(float),G[K],ml,lad)
    else:
        t=fam; G={K:grids(*base(f'wx_long/saved/{t}_d{K}.npz')) for K in (4,5)}; ml=(sum(G[K]['O'] for K in G)/2,sum(G[K]['E'] for K in G)/2)
        for K in (4,5):
            z=np.load(H+f'losses/predC_{t}_{K}.npz'); R+=race({'cold':'Dangerous cold','heat':'Heat','humid':'Humidity'}[t],K,'NOAA National Blend',z['date'],z['si'],z['y'],z['yr'],z['clim'].astype(float),z['version_C'].astype(float),z['re-tuned'].astype(float),G[K],ml)
    pd.DataFrame(R).to_csv(OUT+f'touch_{fam}.csv',index=False)
