import sys,os; os.chdir('/home/claude/nbm'); src=open('score_new.py').read().split("R = [(")[0]; exec(src)
Q_=np.load('/home/claude/wx_long/truth_ev.npz'); RS,SN=Q_['RS'],Q_['SN']; T05=dtm.date(2005,1,1).toordinal(); ST=pd.read_csv('/home/claude/wx_long/stations.csv'); W_='/home/claude/world/'
OK_=~np.isnan(RS); H=(RS>=.25)&(SN>0)&OK_; S1=(RS>=.10)&(SN>0)&OK_; cd=np.array([dtm.date.fromordinal(T05+k).month for k in range(3652)]); num,den=np.zeros((13,384)),np.zeros((13,384))
for m in (10,11,12,1,2,3,4): num[m],den[m]=H[:3652][cd==m].sum(0),OK_[:3652][cd==m].sum(0)
al=num.sum(1)/np.maximum(den.sum(1),1); CL=(num+20*al[:,None])/(den+20)
lg=lambda p:np.log(np.clip(p,1e-6,1-1e-6)/(1-np.clip(p,1e-6,1-1e-6)))
MO=np.load('/home/claude/wx5/mos_night.npz',allow_pickle=True); O15=dtm.date(2015,1,1).toordinal()
def ens(l,date,si):
    ji=np.clip(np.round((ST.lat.values-24)/.25).astype(int),0,104); ii=np.clip(np.round((ST.lon.values+126)/.25).astype(int),0,240); o=np.full((len(date),4),np.nan); from scipy.ndimage import uniform_filter
    for d in np.unique(date):
        f=f'{W_}ens/{dtm.date.fromordinal(int(d)):%Y%m%d}_{l}.npz'
        if not os.path.exists(f): continue
        z=np.load(f); w=date==d; j,i=ji[si[w]],ii[si[w]]; mm=float(z['members']) if 'members' in z.files else 50.
        if 'na_t' not in z.files: continue
        o[w]=c_([uniform_filter(z['na_n'][3]/mm,3)[j,i],uniform_filter(z['na_n'][4]/mm,3)[j,i],(z['na_t'][j,i]/100.-273.15),np.log1p(z['na_m'][0][j,i]/100.)])
    return o
def fitp(X,y,V,T): m,s=X[V].mean(0),X[V].std(0)+1e-6; L=LogisticRegression(C=.5,max_iter=3000).fit((X[V]-m)/s,y[V]); return L.predict_proba((X[T]-m)/s)[:,1],L.predict_proba((X[V]-m)/s)[:,1]
rng=np.random.default_rng(0); out=[]
for K,kind in ((1,'ev'),(2,'d2')):
    RT='/home/claude/reltest/saved/'; s=np.load(RT+f'snow_day{K}.npz'); r=np.load(RT+f'rain_day{K}.npz'); w0=s['yr']>=2021; date,si,yr=[s[k][w0] for k in ('date','si','yr')]; av=lambda z:np.mean([lg(z[f'p{q}']) for q in range(4)],0)
    kr=r['date']*1000+r['si']; ks=date*1000+si; oi=np.argsort(kr); ix=np.clip(np.searchsorted(kr[oi],ks),0,len(kr)-1); hit=kr[oi][ix]==ks; pr=np.where(hit,av(r)[oi][ix],np.nan); ps=av(s)[w0]; y=H[date-T05,si]; assert (S1[date-T05,si]==s['y'][w0].astype(bool)).mean()>.999
    hv=av(np.load(RT+'heavysnow_day2.npz'))[w0] if K==2 else None
    mon=np.array([dtm.date.fromordinal(int(d)).month for d in np.unique(date)])[np.unique(date,return_inverse=True)[1]]; clim=CL[mon,si]; E=ens(K,date,si); t=E[:,2]
    X=c_(([hv] if K==2 else [])+[ps,pr,lg(np.clip(E[:,0],.004,.996)),lg(np.clip(E[:,1],.004,.996)),t,np.abs(t),E[:,3],np.minimum(ps,pr)]); okX=np.isfinite(X).all(1)
    d21=date>=O0; okB=np.zeros(len(y),bool); XB=np.zeros((len(y),8)); callB=np.zeros(len(y),bool); a,b,_,_,_=blend(kind,'snow',date[d21],si[d21]); okB[d21]=a; XB[d21]=np.nan_to_num(b.astype(float)); Xz=Z[kind][date[d21]-O0,si[d21]]; q=Xz[:,2,F.index('q06')]; sn=np.nan_to_num(np.nanmax(np.stack([Xz[:,k,F.index('psn')] for k in (0,1,2)]),0)); callB[d21]=(q>=25)&(sn>=50)
    XB=c_([XB,callB])
    B={'National Blend, re-tuned':(XB,okB)}
    if K==1:
        k=date-O15; g=lambda n:(MO[n][k,si] if MO[n].ndim==2 else MO[n][:,k,si].T); q6,p6,ps_=g('q06').astype(float),g('p06').astype(float),g('pos').astype(float); ps_=np.nanmax(ps_,1); XMo=c_([q6,p6,ps_,p6*ps_/100,q6*ps_/100,(q6>=3)&(ps_>=50),g('tmp').astype(float)[:,2]]); B['GFS MOS, re-tuned']=(np.nan_to_num(XMo),~np.isnan(p6)&~np.isnan(ps_)&~np.isnan(q6)); callM=(q6>=3)&(ps_>=50)
    if K==2: hz=np.load(RT+'heavysnow_day2.npz'); assert (hz['date'][w0]==date).all() and (hz['si'][w0]==si).all(); callM=hz['mos_raw'][w0]>0; B['GFS MOS, re-tuned']=(c_([lg(hz['p_mos'][w0]),callM]),hz['ok'][w0].astype(bool))
    ok=okX&(clim>0); R={}
    for n,(X_,o_) in B.items(): ok&=(o_|(yr<2021))
    def go(X_,o_):
        p,a=np.full(len(y),np.nan),np.zeros(len(y),bool)
        for Y in range(2022,2026): V,T=ok&o_&(yr<Y),ok&(yr==Y); f,v=fitp(X_,y,V,T); p[T]=f; a[T]=f>=cutoff(v,y[V])
        return p,a
    for n,(X_,o_) in B.items(): R[n]=go(X_,o_)
    R['OURS, 25 December']=go(X,ok); calls={'Blend as issued':callB}; 
    calls['MOS as issued']=callM
    np.savez_compressed(f'/home/claude/losses/heavy_snow_{K}.npz',date=date[ok],si=si[ok],y=y[ok],yr=yr[ok],clim=clim[ok],**{n.replace(' ','_').replace(',',''):v[0][ok] for n,v in R.items()},**{'warn_'+n.replace(' ','_').replace(',',''):v[1][ok] for n,v in R.items()},**{'warn_'+n.replace(' ','_'):v[ok] for n,v in calls.items()})
    for per,W in (('2022-2024',(yr>=2022)&(yr<=2024)),('2025',yr==2025),('2022-2025',yr>=2022)):
        T=W&ok; u,iv=np.unique(date[T]//7,return_inverse=True); J=rng.integers(0,len(u),(1000,len(u))); sq=lambda p:np.bincount(iv,(p[T]-y[T])**2); C=sq(clim); O=sq(R['OURS, 25 December'][0]); print(f'== heavy snow day {K} {per}: {int(y[T].sum())} events')
        ho,uo=[np.bincount(iv,v) for v in ((R['OURS, 25 December'][1][T]&y[T]).astype(float),(R['OURS, 25 December'][1][T]|y[T]).astype(float))]
        for n,(p,a) in {**R,**{n:(None,c) for n,c in calls.items()}}.items():
            h,un=[np.bincount(iv,v) for v in ((a[T]&y[T]).astype(float),(a[T]|y[T]).astype(float))]; w=(ho[J].sum(1)/uo[J].sum(1)>h[J].sum(1)/un[J].sum(1)).mean()*100
            print('  %-28s acc %s rank %s warn %.4f | ours ahead: accuracy %s, warnings %.1f%%'%(n,'  -   ' if p is None else '%.4f'%(1-sq(p).sum()/C.sum()),'  -   ' if p is None else '%.4f'%roc_auc_score(y[T],p[T]),h.sum()/un.sum(),'-' if p is None else '%.1f%%'%((O[J].sum(1)<sq(p)[J].sum(1)).mean()*100),w))
