# Rule 9 and rule 3: snow 6, 7, 8 days ahead, ours with yesterday's ECMWF and yesterday's Blend, against ECMWF and the National Blend. Michael Hugh Harrington. Patent Pending. Measured values only.
import sys,os; K=int(sys.argv[1]); L_='/home/claude/losses/'; os.chdir('/home/claude/world'); src=open('long_fair.py').read().split("if E is not None: walk(")[0]; exec(src)
import glob
O21=dtm.date(2021,1,1).toordinal(); OD=1826
def blend(lead,own=False):
    fn=L_+f'snowblend_{lead}.npy'
    if os.path.exists(fn): G=np.load(fn)
    else:
        G=np.full((OD,NS,8),np.nan,np.float32); B=lead-1; e0=5+24*B+12; sid={s:i for i,s in enumerate(ST.sid if 'sid' in ST else pd.read_csv('/home/claude/wx_long/stations.csv').sid)}
        for f in glob.glob(L_+'NBEfar/K*.csv')+glob.glob('/home/claude/wx_long/NBE/K*.csv'):
            A=pd.read_csv(f,low_memory=False)
            if A.empty: continue
            rt=pd.to_datetime(A.runtime); ld=((pd.to_datetime(A.ftime)-rt).dt.total_seconds()/3600).round().astype(int).values; w=ld==e0
            if not w.any(): continue
            k=np.array([x.toordinal() for x in rt.dt.date])+B-O21; w&=(k>=0)&(k<OD); v=np.column_stack([pd.to_numeric(A[c],errors='coerce') if c in A else np.full(len(A),np.nan) for c in ('tmp','dpt','wsp','p12','q12','psn','s12','txn')]).astype(np.float32); G[k[w],sid[f.split('/')[-1][1:4]]]=v[w]
        np.save(fn,G)
    k=date-O21; X=np.full((len(y),8),np.nan,np.float32); w=(k>=0)&(k<OD); X[w]=G[k[w],si[w]]; tmp,_,_,p12,q12,psn,s12,_=X.T; ok=~np.isnan(p12); lp=lambda v:np.log1p(np.maximum(np.nan_to_num(v),0))
    return ok,np.nan_to_num(c_([lp(q12),p12,psn,lp(s12),p12*np.nan_to_num(psn)/100,tmp])).astype(np.float32)
okB,XB=blend(K); okP,XP=blend(K+1); print('Blend same evening',{int(v):round(float(okB[yr==v].mean()),3) for v in np.unique(yr)},'yesterday',{int(v):round(float(okP[yr==v].mean()),3) for v in np.unique(yr)})
fn=f'lfeat_{K+1}.npz'; q=np.load(fn); print(fn,q['F'].shape,E.shape); m={int(d):i for i,d in enumerate(q['date'])}
E1=np.full((len(y),q['F'].shape[2]),np.nan,np.float32); ix=np.array([m.get(int(d),-1) for d in UD])[PX]; g=ix>=0; E1[g]=q['F'][ix[g],si[g]]; h1=~np.isnan(E1[:,0]); print('yesterday ECMWF',round(float(h1[hasE].mean()),3)); E0=E
def ecy(sz): N=7*sz; tc=np.nan_to_num(E1[:,N+6]); return c_([L(E1[:,N]),L(E1[:,N+1]),L(E1[:,N+3]),tc,np.maximum(tc,0)*L(E1[:,N+1])])   # sizes 1, 3, 9 and 33 boxes
OXA,XTA=OX,XT
walk(c_([ecx(0),lc]),hasE,'ECMWF re-tuned'); walk(c_([gfx(0),lc]),hasG,'NOAA GEFS re-tuned'); walk(OXA,use,'Ours, as in the fair race',True)
OX=c_([OXA]+[np.nan_to_num(ecy(s))*h1[:,None] for s in (0,1,3,5)]+[h1,XP,okP]); XT=c_([XTA,np.where(h1[:,None],E1,np.nan),np.where(okP[:,None],XP,np.nan)]).astype(np.float32); walk(OX,use,'OURS',True)
rng=np.random.default_rng(0)
def yB():
    p,a=np.full(len(y),np.nan),np.zeros(len(y),bool)
    for Y in range(2022,2026):
        V,T=okB&(yr<Y)&(yr>=max(Y-2,2021)),okB&(yr==Y)
        if T.any() and y[V].sum()>20: p[T]=lr(XB,V,T); a[T]=p[T]>=cutoff(lr(XB,V,V),y[V])
    return p,a
def show(names,T,per):
    if y[T].sum()<20: return
    print(f'== snow {K} days, {per}: {len(np.unique(date[T]))} evenings, {int(y[T].sum())} events'); wk=date[T]//7; u,inv=np.unique(wk,return_inverse=True); J=rng.integers(0,len(u),(1000,len(u))); s=lambda p:np.bincount(inv,(p[T]-y[T])**2); e0=np.bincount(inv,(clim[T]-y[T])**2); o=s(R['OURS'][0])
    for n in names:
        p,a=R[n]; e=s(p); print(f"  {n:28s} acc {1-e.sum()/e0.sum():+.4f} rank {roc_auc_score(y[T],p[T]):.4f} warn {csi(a[T],y[T]):.4f} | OURS ahead {100*(o[J].sum(1)<e[J].sum(1)).mean():.1f}%",flush=True)
fair=np.all([~np.isnan(R[n][0]) for n in R],0); show(list(R),fair&(yr<=2024),'fair race against ECMWF, 2022-2024'); show(list(R),fair&(yr==2025),'2025')
R['National Blend, re-tuned']=yB(); nn=['National Blend, re-tuned','ECMWF re-tuned','OURS']; b=fair&~np.isnan(R[nn[0]][0]); show(nn,b&(yr<=2024),'against the Blend, 2022-2024'); show(nn,b&(yr==2025),'2025')
np.savez_compressed(L_+f'snow678_{K}.npz',date=date[fair],si=si[fair],y=y[fair],yr=yr[fair],**{n.replace(' ','_'):R[n][0][fair] for n in R})
