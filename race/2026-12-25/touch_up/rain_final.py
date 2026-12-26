import sys; sys.argv=['x','final']; s=open('/home/claude/touch/rain_eng.py').read().split("if __name__")[0]; exec(s)
from sklearn.metrics import roc_auc_score
for k in LS: d=D[k]; dull=(d.y==0)&(d.E[:,10]<.05)&(d.clim<.006); r=np.random.default_rng(k).random(len(d.y))<.2; S.KP=getattr(S,'KP',{}); S.KP[k]=np.where(dull,np.where(r,5.,0.),1.).astype(np.float32)
pad=lambda P:{K:np.r_[P[K],np.full(len(D[K].y)-len(P[K]),np.nan)] for K in le}; rd=lambda f:pad(pickle.load(open(HERE+f,'rb')))
PC=rd('R_sizes___ladder.pkl'); SA=rd('R_sizes___ladder___memory__penalty_30.pkl')
for K in le: assert (D[K].yr[:len(pickle.load(open(HERE+'R_sizes___ladder.pkl','rb'))[K])]<2025).all()
M={K:memory(K,PC,2025) for K in LS}; NA=go('final',BASE,M,pb=30,pe=30,years=[2025])
def cut(p,y): c=np.unique(np.quantile(p,np.linspace(.5,.9995,400))); f=lambda k:((p>=k)&(y>0)).sum()/max(((p>=k)|(y>0)).sum(),1); return c[int(np.argmax([f(k) for k in c]))]
rows=[]
for K in le:
    d=D[K]; w25=d.yr==2025; X=np.c_[ecr(d.E,0),d.lc]; o1,o2=walk(X,d,range(2019,2026)),walk(X,d,range(2019,2026),back=2); better=lambda m:o1 if ((o1[m]-d.y[m])**2).sum()<=((o2[m]-d.y[m])**2).sum() else o2
    dv=(d.yr<2025)&np.isfinite(o1)&np.isfinite(o2); O=np.full(len(d.y),np.nan); O[dv]=better(dv)[dv]; m5=w25&np.isfinite(o1); O[m5]=better(m5)[m5]; p=SA[K].copy(); p[w25]=NA[K][w25]
    for per,m in (('2019-2024 (search)',dv),('2025 (sealed)',m5),('2019-2025',dv|m5)):
        m=m&np.isfinite(p)&np.isfinite(O); y=d.y[m]; bs=lambda q:1-((q[m]-y)**2).sum()/((d.clim[m]-y)**2).sum(); hit=[0,0,0,0]
        for Yv in np.unique(d.yr[m]):
            v=(d.yr<Yv)&np.isfinite(p)&np.isfinite(O); t=m&(d.yr==Yv)
            if d.y[v].sum()<50: continue
            for j,q in enumerate((p,O)): c=cut(q[v],d.y[v]); hit[2*j]+=((q[t]>=c)&(d.y[t]>0)).sum(); hit[2*j+1]+=((q[t]>=c)|(d.y[t]>0)).sum()
        r=['Heavy rain',K,per,int(y.sum()),len(np.unique(d.date[m])),round(bs(p),4),round(bs(O),4),round(gain(p,O,d,m),3),round(redraw(p,O,d,m,2000),1),round(roc_auc_score(y,p[m]),4),round(roc_auc_score(y,O[m]),4),round(hit[0]/max(hit[1],1),4),round(hit[2]/max(hit[3],1),4)]; rows.append(r); print(*r,sep=' | ',flush=True)
    np.savez_compressed(HERE+f'rain_final_forecasts_day{K}.npz',date=d.date,station=d.si,y=d.y,year=d.yr,clim=d.clim.astype(np.float32),ours=p.astype(np.float32),ecmwf_all_years=o1.astype(np.float32),ecmwf_two_years=o2.astype(np.float32),ecmwf_used=O.astype(np.float32))
pd.DataFrame(rows,columns='weather day period events evenings accuracy_ours accuracy_ECMWF error_saved_pct ahead_pct_of_redraws ranking_ours ranking_ECMWF warnings_ours warnings_ECMWF'.split()).to_csv(HERE+'FINAL-HEAVY-RAIN-9-14.csv',index=False); print('done')
