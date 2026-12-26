import numpy as np
rng=np.random.default_rng(0)
for t in('heat','humid','cold'):
    for K in(4,5):
        z=np.load(f'predC_{t}_{K}.npz'); y=z['y'].astype(float); c=z['clim']; m=np.isfinite(z['version_C'])&np.isfinite(z['re-tuned'])&(z['yr']>=2022); u,iv=np.unique(z['date'][m]//7,return_inverse=True); f=lambda p:np.bincount(iv,(p[m]-y[m])**2); a,b,k=f(z['version_C']),f(z['re-tuned']),f(c); J=rng.integers(0,len(u),(2000,len(u)))
        print(t,K,'pooled 2022-25 ours %.4f Blend %.4f ahead %.1f%% of redraws'%(1-a.sum()/k.sum(),1-b.sum()/k.sum(),100*(a[J].sum(1)<b[J].sum(1)).mean()),{int(Y):(round(float(1-((z['version_C'][z['yr']==Y]-y[z['yr']==Y])**2).sum()/((c[z['yr']==Y]-y[z['yr']==Y])**2).sum()),4),round(float(1-((z['re-tuned'][z['yr']==Y]-y[z['yr']==Y])**2).sum()/((c[z['yr']==Y]-y[z['yr']==Y])**2).sum()),4)) for Y in range(2022,2026)})
