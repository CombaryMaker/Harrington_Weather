# Touch-up for the 1-day station races against NOAA's National Blend: cold, heat, humidity, thunderstorms, freezing rain. Rules: RULES-TOUCH-UP.txt.
import os,sys; sys.path.insert(0,'/home/claude/touch'); import touch as TU
os.chdir('/home/claude/nbm'); src=open('score_new.py').read().split("out, won, tot, loss = [], 0, 0, []")[0]; exec(src)
import pandas as _pd; rows=[]
for nm,k,t,kind,get in R:
    if t in ('rain','snow'): continue
    date,si,y,yr,clim,p=get(); date=np.asarray(date).astype(np.int64); ok,X,_,call,raw=blend(kind,t,date,si); X=np.nan_to_num(X.astype(float)); use=ok&(clim>0); q=np.full(len(y),np.nan)
    for Y in range(2022,2026):
        V,T=use&(yr<Y),use&(yr==Y)
        if not T.any() or y[V].sum()<20: continue
        m,s=X[V].mean(0),X[V].std(0)+1e-6; q[T]=LogisticRegression(C=.5,max_iter=3000).fit((X[V]-m)/s,y[V]).predict_proba((X[T]-m)/s)[:,1]
    print(nm,'history of our forecasts from',int(yr[np.isfinite(p)].min()),'date range',date.min(),date.max(),flush=True)
    g=TU.grids(date,si,y.astype(np.float32),p.astype(float),clim.astype(np.float32)); rows+=TU.race(nm,1,'NOAA National Blend',date,si,y,yr,clim.astype(float),np.where(use,p,np.nan).astype(float),q,g)
_pd.DataFrame(rows).to_csv('/home/claude/touch/touch_day1.csv',index=False)
