# SNOW ROUND 2, THE ONE TEST ON 2025. Frozen design E. Michael Hugh Harrington. Patent Pending. AI-assisted. Measured values only.
# E = the average (in log-odds) of two forecasts: D (six sizes + ladder + station memory, days 6-13 learned together, newer winters count more) and D + NOAA's ensemble.
s=open('t7.py').read().split("if __name__")[0].replace("S=Pool([6,7,8,9,10,11,12,13],cols=36)","S=Pool([6,7,8,9,10,11,12,13],True,cols=36)").replace("    A=np.concatenate([XX[K] for K in LS]);","    A=np.concatenate([XX[K][D[K].yr<2025] for K in LS]);")
exec(s); import glob
pad=lambda P:{K:np.r_[P[K],np.full(len(D[K].y)-len(P[K]),np.nan)] for K in le}; rd=lambda f:pad(pickle.load(open(HERE+f,'rb')))
PC=rd('P_C_base__sizes___ladder___days_6_12.pkl'); SD=rd('P_D___C___station_memory__strict_end_date.pkl'); SG=rd("P_D___NOAA_s_ensemble.pkl")
for K in le: assert (D[K].yr[:np.isfinite(PC[K]).nonzero()[0].max()+1]<2025).all()
def memory(K,tauS=4.):
    out=np.zeros((len(D[K].y),2),np.float32)
    for Yv in range(2020,2026):
        o,e=np.zeros(NS),np.zeros(NS); end=dt.date(Yv-1,12,18).toordinal()
        for k in le:
            m=np.isfinite(PC[k])&(D[k].date<=end); o+=np.bincount(D[k].si[m],D[k].y[m],NS)/len(le); e+=np.bincount(D[k].si[m],PC[k][m],NS)/len(le)
        a=np.log((o+tauS)/(e+tauS)); w=D[K].yr==Yv; out[w,0]=a[D[K].si[w]]; out[w,1]=out[w,0]*lg(D[K].E[w,1])
    return out
def new(extra,pe):
    X={K:np.c_[BASE[K],extra[K]].astype(np.float32) for K in LS}; nb=BASE[LS[0]].shape[1]; Z=S.scale(X); del X; gc.collect(); return S.run(Z,np.r_[np.full(nb,3.),np.full(Z[LS[0]].shape[1]-1-nb,pe)],le,2.,4.,years=[2025])
M={K:memory(K) for K in LS}; NA=new(M,10); G=center({K:gefs(K) for K in LS}); NB=new({K:np.c_[M[K],G[K]] for K in LS},10)
def cut(p,y): c=np.unique(np.quantile(p,np.linspace(.5,.9995,400))); f=lambda k:((p>=k)&(y>0)).sum()/max(((p>=k)|(y>0)).sum(),1); return c[int(np.argmax([f(k) for k in c]))]
from sklearn.metrics import roc_auc_score
rows=[]
for K in le:
    d=D[K]; w25=d.yr==2025; X=np.c_[ecx(d.E,0),d.lc]; o1,o2=walk(X,d,range(2019,2026)),walk(X,d,range(2019,2026),back=2); better=lambda m:o1 if ((o1[m]-d.y[m])**2).sum()<=((o2[m]-d.y[m])**2).sum() else o2
    dv=(d.yr<2025)&np.isfinite(o1)&np.isfinite(o2); O=np.full(len(d.y),np.nan); O[dv]=better(dv)[dv]; m5=w25&np.isfinite(o1); O[m5]=better(m5)[m5]                       # the opponent's better version, picked on each period itself
    a,b=SD[K].copy(),SG[K].copy(); a[w25],b[w25]=NA[K][w25],NB[K][w25]; E=sg((LG(a)+LG(b))/2); res={'ours':E,'D only (for the record)':a}
    for n,p in res.items():
        for per,m in (('2019-2024 (search)',dv),('2025 (sealed)',m5),('2019-2025',dv|m5)):
            m=m&np.isfinite(p)&np.isfinite(O); y=d.y[m]; bs=lambda q:1-((q[m]-y)**2).sum()/((d.clim[m]-y)**2).sum(); wo,we=0,0
            hit=[0,0,0,0]
            for Yv in np.unique(d.yr[m]):
                v=(d.yr<Yv)&np.isfinite(p)&np.isfinite(O); t=m&(d.yr==Yv)
                if d.y[v].sum()<50: continue
                for j,q in enumerate((p,O)): c=cut(q[v],d.y[v]); hit[2*j]+=((q[t]>=c)&(d.y[t]>0)).sum(); hit[2*j+1]+=((q[t]>=c)|(d.y[t]>0)).sum()
            r=[n,K,per,int(y.sum()),len(np.unique(d.date[m])),round(bs(p),4),round(bs(O),4),round(gain(p,O,d,m),3),round(redraw(p,O,d,m,2000),1),round(roc_auc_score(y,p[m]),4),round(roc_auc_score(y,O[m]),4),round(hit[0]/max(hit[1],1),4),round(hit[2]/max(hit[3],1),4)]; rows.append(r); 
            if n=='ours': print(*r,sep=' | ',flush=True)
    np.savez_compressed(HERE+f'final_forecasts_day{K}.npz',date=d.date,station=d.si,y=d.y,year=d.yr,clim=d.clim.astype(np.float32),ours=E.astype(np.float32),D=a.astype(np.float32),D_plus_NOAA=b.astype(np.float32),ecmwf_all_years=o1.astype(np.float32),ecmwf_two_years=o2.astype(np.float32),ecmwf_used=O.astype(np.float32))
pd.DataFrame(rows,columns='forecast day period events evenings accuracy_ours accuracy_ECMWF error_saved_pct ahead_pct_of_redraws ranking_ours ranking_ECMWF warnings_ours warnings_ECMWF'.split()).to_csv(HERE+'FINAL-SNOW-ROUND-2.csv',index=False); print('done')
