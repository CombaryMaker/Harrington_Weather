import numpy as np,pandas as pd,datetime as dt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
ST=pd.read_csv('/home/claude/rrfs/stations.csv'); la,lo=ST.lat.values,ST.lon.values; reg=np.digitize(la,[40])*3+np.digitize(lo,[-105,-90]); RN=['SW','S Plains','SE/MidAtl','NW','N Plains/Mdw','Lakes/NE']
lg=lambda p:np.log(np.clip(p,1e-6,1-1e-6)/(1-np.clip(p,1e-6,1-1e-6)))
for K in(6,7,8,10):
    z=np.load(f'snow678_{K}.npz' if K<9 else 'final_snow_10.npz'); y=z['y'].astype(float); yr=z['yr']; o=z['OURS' if K<9 else 'ours'].astype(float); e=z['ECMWF_re-tuned' if K<9 else 'ecmwf'].astype(float)
    m=np.isfinite(o)&np.isfinite(e)&(yr>=2022); y,yr,o,e,d,s=y[m],yr[m],o[m],e[m],z['date'][m],z['si'][m]; c0=y.mean(); base=((y-c0)**2).sum()
    print(f'=== day {K}: events {int(y.sum())}, of {len(y)}; squared error ours {((o-y)**2).sum():.1f} ECMWF {((e-y)**2).sum():.1f}; mean chance ours {o.mean()*100:.2f} ECMWF {e.mean()*100:.2f} happened {c0*100:.2f}')
    for n,p in(('ours',o),('ecmwf',e)):
        L=LogisticRegression(C=1e6,max_iter=2000).fit(lg(p)[:,None],y); print('  ',n,'slope %.3f (1 = right size, below 1 = overconfident) rank %.4f max %.2f'%(L.coef_[0,0],roc_auc_score(y,p),p.max()),'| hindsight-corrected error %.1f'%((L.predict_proba(lg(p)[:,None])[:,1]-y)**2).sum())
        print('     ',' '.join(f'{a:.2f}-{b:.2f}: n{int(((p>=a)&(p<b)).sum())} said {p[(p>=a)&(p<b)].mean()*100:.0f} got {y[(p>=a)&(p<b)].mean()*100:.0f};' for a,b in((.02,.05),(.05,.1),(.1,.2),(.2,.4),(.4,1.01)) if ((p>=a)&(p<b)).any()))
    q=(o-y)**2-(e-y)**2; print('   correlation of log-odds %.3f; simple half-and-half error %.1f'%(np.corrcoef(lg(o),lg(e))[0,1],(((o+e)/2-y)**2).sum()))
    print('   error difference (+ = we lose): event cases %.1f, no-event cases %.1f'%(q[y==1].sum(),q[y==0].sum()),'| year',{int(Y):round(float(q[yr==Y].sum()),1) for Y in np.unique(yr)})
    mo=np.array([dt.date.fromordinal(int(x)).month for x in d]); print('   month',{int(M):round(float(q[mo==M].sum()),1) for M in(10,11,12,1,2,3,4)},'| region',{RN[r]:round(float(q[reg[s]==r].sum()),1) for r in range(6)})
    u,iv=np.unique(d,return_inverse=True); w=np.bincount(iv,q); i=np.argsort(-np.abs(w))[:6]; print('   biggest single evenings',[(str(dt.date.fromordinal(int(u[j]))),round(float(w[j]),2)) for j in i],'total',round(float(q.sum()),2))
    if K<9: print('   NOAA alone error %.1f'%((z['NOAA_GEFS_re-tuned'][m]-y)**2).sum(),'climatology-like base %.1f'%base)
