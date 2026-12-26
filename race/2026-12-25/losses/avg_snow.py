# Equal-weight average of our snow forecast and ECMWF's re-tuned one. No fitting. First seen while diagnosing, so not a pre-registered test.
import numpy as np
for K in(6,7,8,10):
    z=np.load(f'snow678_{K}.npz' if K<9 else 'final_snow_10.npz'); y=z['y'].astype(float); yr=z['yr']; o=z['OURS' if K<9 else 'ours'].astype(float); e=z['ECMWF_re-tuned' if K<9 else 'ecmwf'].astype(float)
    for nm,w in (('2022-2024',(yr>=2022)&(yr<=2024)),('2025',yr==2025)):
        m=np.isfinite(o)&np.isfinite(e)&w
        if not m.any(): continue
        d=z['date'][m]; u,iv=np.unique(d//7,return_inverse=True); J=np.random.default_rng(0).integers(0,len(u),(2000,len(u))); f=lambda p:np.bincount(iv,(p[m]-y[m])**2); E=f(e)
        for n,p in(('ours',o),('average',(o+e)/2)): q=f(p); print(K,nm,n,'error %.2f%% lower than ECMWF, ahead %.1f%%'%(100*(1-q.sum()/E.sum()),100*(q[J].sum(1)<E[J].sum(1)).mean()),{int(Y):round(100*(1-((p[m&(yr==Y)]-y[m&(yr==Y)])**2).sum()/((e[m&(yr==Y)]-y[m&(yr==Y)])**2).sum()),2) for Y in np.unique(yr[m])})
