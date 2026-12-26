# Version C (rule 2). Usage: python3 nbC.py cold|heat|humid 4|5
import sys; src=open('/home/claude/losses/nb45.py').read().split("ok=okN&okP")[0]; exec(src)
import datetime as dtm,os
from wxcalc import heat_index,wind_chill
L='/home/claude/losses/'; W='/home/claude/world/'; O21=guidlib.O0; OD=guidlib.OD; NS=384
def KF(k): return (k-273.15)*1.8+32
def far(lead):     # older Blend beyond 126 hours, from NBEfar
    fn=L+f'guid_far_{lead}.npy'
    if os.path.exists(fn): return np.load(fn)
    import pandas as pd,glob; G=np.full((OD,NS,2,8),np.nan,np.float32); B=lead-1; e0=5+24*B
    for f in glob.glob('/home/claude/wx_long/NBE/K*.csv')+glob.glob(L+'NBEfar/K*.csv'):
        A=pd.read_csv(f,low_memory=False); s=f.split('/')[-1][1:4]
        if A.empty: continue
        rt=pd.to_datetime(A.runtime); ld=((pd.to_datetime(A.ftime)-rt).dt.total_seconds()/3600).round().astype(int).values
        if not np.isin(ld,(e0,e0+12)).any(): continue
        v=np.column_stack([pd.to_numeric(A[c],errors='coerce') if c in A else np.full(len(A),np.nan) for c in ('tmp','dpt','wsp','p12','q12','psn','s12','txn')]).astype(np.float32); k=np.array([x.toordinal() for x in rt.dt.date])+B-O21
        for a,L_ in enumerate((e0,e0+12)): w=(ld==L_)&(k>=0)&(k<OD); G[k[w],guidlib.sidx[s],a]=v[w]
    np.save(fn,G); return G
def bl(G):         # Blend values of the event at the station: matrix, main value
    k=date-O21; X=np.full((len(si),8),np.nan,np.float32); w=(k>=0)&(k<OD); X[w]=G[k[w],si[w],1 if TG=='cold' else 0]; tmp,dpt,wsp,_,_,_,_,nx=X.T; nx=np.where(np.abs(nx)>200,np.nan,nx); ok_=~np.isnan(tmp)
    if TG=='cold': lo=np.fmin(tmp,nx); mph=wsp*1.15078; q=c_([np.fmin(wind_chill(tmp,mph),wind_chill(lo,mph)),lo,mph])
    elif TG=='heat': hi=np.fmax(tmp,nx); q=c_([heat_index(hi,dpt),hi,dpt])
    else: q=c_([dpt,tmp])
    return ok_,q
def valgrid(q): g=np.full((OD,NS),np.nan,np.float32); k=date-O21; w=k>=0; g[k[w],si[w]]=q[w]; return g
GP=far(K+1) if K==5 else guidlib.build('NBE',19,K+1); okP,XP=bl(GP)
def memory(q,lead):   # recent error of a guidance value at the station, over before the run day
    z5=np.load('/home/claude/wx5/truth.npz'); off=O21-dtm.date(2005,1,1).toordinal(); obs=z5[{'cold':'wcmin','heat':'himax','humid':'tdmax'}[TG]][off:off+OD]; e=obs-valgrid(q); okk=~np.isnan(e); e0=np.nan_to_num(e); F=[]
    for tau in (7.,30.):
        num=np.zeros((OD,NS),np.float32); den=num.copy(); a=np.exp(-1/tau); n=d=np.zeros(NS)
        for k in range(OD): n=n*a+e0[k]; d=d*a+okk[k]; num[k],den[k]=n,d
        j=date-(K-1)-1-O21; b=np.where(j>=0,num[np.maximum(j,0),si]/(den[np.maximum(j,0),si]+1.),0); F+=[b,np.nan_to_num(q)+b]
    return c_(F)
MB=memory(XP[:,0],K+1)
# GEFS mean and spread
KN='cold' if TG=='cold' else 'pm'; J=(K-1); GF=np.full((OD+10,2,2,6,2,NS),np.nan,np.float32)
import glob
for f in glob.glob(L+f'g45_{KN}/*.npy'):
    k=dtm.datetime.strptime(f[-12:-4],'%Y%m%d').toordinal()+J-O21
    if 0<=k<OD: GF[k]=np.load(f)[K-4]
k=date-O21; kk=np.clip(k,0,OD-1); g=GF[kk,:,:,:,:,si]; g[k<0]=np.nan      # row, avg/spr, hour, field, size
okG=~np.isnan(g[:,0,0,0,0]); F=[]
def td(T,RH): Tc=(T-273.15); a=np.log(np.clip(RH,1,100)/100)+17.625*Tc/(243.04+Tc); return (243.04*a/(17.625-a))*1.8+32
for s_ in (0,1):
    T=KF(g[:,0,:,0,s_]); Td=td(g[:,0,:,0,s_],g[:,0,:,1,s_]); Wm=np.hypot(g[:,0,:,2,s_],g[:,0,:,3,s_])*2.23694
    if TG=='cold': F+=[np.fmin(*wind_chill(T,Wm).T),np.fmin(*T.T),np.fmin(*KF(g[:,0,:,5,s_]).T)]
    elif TG=='heat': F+=[np.fmax(*heat_index(T,Td).T),np.fmax(*T.T),np.fmax(*KF(g[:,0,:,4,s_]).T),np.fmax(*Td.T)]
    else: F+=[np.fmax(*Td.T),np.fmax(*T.T)]
F+=[g[:,1,:,0,0].mean(1)*1.8,g[:,1,:,1,0].mean(1)]; XG=np.nan_to_num(c_(F)).astype(np.float32); sp=XG[:,-2]; thr={'cold':0,'heat':100,'humid':70}[TG]; XG=c_([XG,(XG[:,0]-thr)/(1+sp)]); MG=memory(XG[:,0],K)
blocks=[own,XP,XM,MB,XG,MG]; okE=np.ones(len(y),bool)
if TG=='cold':
    R_=[]; latg=None
    import pandas as pd; ST=pd.read_csv('/home/claude/wx_long/stations.csv'); ji=np.round((ST.lat.values-24)/.25).astype(int); ii=np.round((ST.lon.values+126)/.25).astype(int)
    from scipy.ndimage import uniform_filter
    for l in (K,K+1):
        fn=L+f'ect_{l}.npy'
        if os.path.exists(fn): E_=np.load(fn)
        else:
            E_=np.full((OD,NS,2),np.nan,np.float32); LAok=(ji>=0)&(ji<105)&(ii>=0)&(ii<241)
            for f in glob.glob(W+f'ens/202*_{l}.npz'):
                q=dtm.datetime.strptime(f.split('/')[-1][:8],'%Y%m%d').toordinal()-O21
                if not 0<=q<OD: continue
                zz=np.load(f)
                if 'na_t' not in zz.files: continue
                a=KF(zz['na_t'].astype(np.float32)/100)
                for m,s_ in enumerate((1,13)): b=uniform_filter(a,s_) if s_>1 else a; E_[q,LAok,m]=b[ji[LAok],ii[LAok]]
            np.save(fn,E_)
        X=np.full((len(si),2),np.nan,np.float32); w=k>=0; X[w]=E_[k[w],si[w]]; R_.append(X)
    a,b=R_; okE=~np.isnan(a[:,0]); b=np.where(np.isnan(b),a,b); XE=np.nan_to_num(c_([a,b,a[:,:1]-b[:,:1]])); ME=memory(XE[:,0],K); blocks+=[XE,ME]
print('missing cells inside scored rows, by block',[round(float(np.isnan(np.asarray(b,float)[okN&okP&okG&okE&use]).mean()),5) for b in blocks]); blocks=[np.nan_to_num(b) for b in blocks]; own,XP,XM=blocks[:3]
okC=okN&okP&okG&okE&use&(okM if K==4 or True else True); ok=okC
print(TG,K,'rows',int((ok&(yr>=2022)).sum()),'events',int(y[ok&(yr>=2022)].sum()),'| share of Blend evenings kept %.3f'%((ok&(yr>=2022)).sum()/(okN&use&(yr>=2022)).sum()),'columns',sum(b.shape[1] for b in blocks))
M={'NOAA National Blend, re-tuned':yearly(XN,ok),'NOAA National Blend, as issued':(rawN.astype(float),rawN),'Ours, 23 December':yearly(own,ok),'CONTROL guidance alone':yearly(c_([XP,XM]),ok),'Ours, version A (no Blend)':yearly(c_([own,XM]+blocks[4:]),ok),'Ours, version B':yearly(c_([own,XP,XM]),ok),'Ours, version C':yearly(c_(blocks),ok)}
rest=open('/home/claude/losses/nb45.py').read().split("rng=np.random.default_rng(0); out=[]\n")[1].split('\n',1); 
rng=np.random.default_rng(0); out=[]; np.savez_compressed(L+f'predC_{TG}_{K}.npz',date=date[ok],si=si[ok],y=y[ok],yr=yr[ok],clim=clim[ok],**{n.split(',')[-1].strip().replace(' ','_')[:12]:M[n][0][ok] for n in M if 'issued' not in n})
exec(rest[1].replace('score_{TG}','scoreC_{TG}'))
