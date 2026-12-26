# The touched-up snow and heavy-rain forecasts, days 1 to 5, against NOAA's National Blend (re-tuned yearly as before). Same rows before and after.
import os,sys,numpy as np; sys.path.insert(0,'/home/claude/touch'); import tm
out=[]; FC=lambda nm,K:np.load(f'/home/claude/touch/forecasts_{nm.replace(" ","_")}_{K}.npz')
os.chdir('/home/claude/nbm'); src=open('score_new.py').read().split("out, won, tot, loss = [], 0, 0, []")[0]; exec(src)
def lookup(z,date,si,key): a=z['date'].astype(np.int64)*1000+z['si']; o=np.argsort(a); k=np.asarray(date).astype(np.int64)*1000+si; i=np.clip(np.searchsorted(a[o],k),0,len(a)-1); return np.where(a[o][i]==k,z[key][o][i],np.nan)
for nm,k,t,kind,get in R:
    if t not in ('rain','snow'): continue
    date,si,y,yr,clim,p=get(); ok,X,_,call,raw=blend(kind,t,date,si); X=np.nan_to_num(X.astype(float)); use=ok&(clim>0); q=np.full(len(y),np.nan)
    for Y in range(2022,2026):
        V,T=use&(yr<Y),use&(yr==Y)
        if not T.any() or y[V].sum()<20: continue
        m,s=X[V].mean(0),X[V].std(0)+1e-6; q[T]=LogisticRegression(C=.5,max_iter=3000).fit((X[V]-m)/s,y[V]).predict_proba((X[T]-m)/s)[:,1]
    z=FC(nm,k); b,a=lookup(z,date,si,'before'),lookup(z,date,si,'after'); print(nm,k,'rows matched %.3f'%np.isfinite(a[use&(yr>=2022)]).mean(),'same as raced %.5f'%np.nanmax(np.abs(b-p)[np.isfinite(b)&np.isfinite(p)]),flush=True)
    for r in tm.metrics(np.asarray(date),y.astype(float),yr,clim,{'before':b,'after':a},q): out.append(dict(weather=nm,day=k,opponent='NOAA National Blend',**r))
os.chdir('/home/claude/wx_long'); sys.path.insert(0,'.'); exec(open('boot.py').read().split("rng = ")[0])
for t,nm in (('snow','Snow'),('rain','Heavy rain')):
    for k in (3,4,5):
        kn,q=noaa(t,k); z=FC(nm,k); ko=z['date'].astype(np.int64)*1000+z['si']; o=np.argsort(kn); i=np.clip(np.searchsorted(kn[o],ko),0,len(kn)-1); e=np.where(kn[o][i]==ko,q[o][i],np.nan); print(nm,k,'rows with the Blend %.3f'%np.isfinite(e).mean(),flush=True)
        for r in tm.metrics(z['date'],z['y'].astype(float),z['yr'],z['clim'].astype(float),{'before':z['before'].astype(float),'after':z['after'].astype(float)},e): out.append(dict(weather=nm,day=k,opponent='NOAA National Blend',**r))
import pandas as pd; d=pd.DataFrame(out); d.to_csv('/home/claude/touch/touch_vs_blend.csv',index=False); print(d[['weather','day','period','accuracy_before','accuracy_after','accuracy_opponent','ranking_after','ranking_opponent','warnings_before','warnings_after','warnings_opponent','ahead_after_pct']].to_string(index=False))
