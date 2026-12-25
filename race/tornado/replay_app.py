import sys; sys.path.insert(0,'pipeline'); import numpy as np, joblib, datetime as dtm, lightgbm as lgb, torn_live as T
M=joblib.load('models/tornado.joblib'); Z=np.load('base.npz'); days=Z['days']; O=Z['d1_1200']; O2=Z['d2_1730']; z=np.load('fl.npz'); ids,live=z['ids'],z['live']; X=np.memmap('fl_X.bin',np.float32,'r',shape=tuple(z['shape'])); st=np.r_[0,np.cumsum(live.sum(1))]
tr=[lgb.Booster(model_file=f'L_tree{q}.txt') for q in (0,1)]; rng=np.random.default_rng(5); pickd=sorted(rng.choice(np.nonzero(days[ids]>=dtm.date(2025,1,1).toordinal())[0],12,replace=False))
print('day | points in the trees same | largest input difference (relative) | inputs off by more than 0.1% | largest difference in the chance, stored inputs vs app | highest chance')
def web(d):
    A='https://www.spc.noaa.gov/products/outlook/archive/'; y=d-dtm.timedelta(1); return T.outlook(T.get(f'{A}{d.year}/day1otlk_{d:%Y%m%d}_1200-shp.zip'),M['lat'],M['lon']),T.outlook(T.get(f'{A}{y.year}/day2otlk_{y:%Y%m%d}_1730-shp.zip'),M['lat'],M['lon'])
for c,q in enumerate(pickd):
    a=ids[q]; d=dtm.date.fromordinal(int(days[a])); f=np.load(f'h40/{d:%Y%m%d}.npz')
    if c<3: d1,d2=web(d); mod=T.storm_model; src='fresh from NOAA'            # three days downloaded again by the app's own code
    else: d1,d2=np.nan_to_num(O[a]),(None if np.isnan(O2[a,0,0]) else O2[a]); mod=lambda _:(f['u'],f['e']); src='stored'
    zz,x,l=T.forecast(M,d,d1,d2,mod,True); r=np.asarray(X[st[q]:st[q+1]]); same=(l==live[q]).all(); r=r[:,M['cols']]; x=x[:,M['cols']]
    if not same: print(d,'different points',l.sum(),live[q].sum()); continue
    df=np.abs(np.nan_to_num(x)-np.nan_to_num(r))/np.maximum(np.abs(np.nan_to_num(r)),.05); C=np.stack([np.where(np.isnan(r[:,k]),0,1+np.searchsorted(E,r[:,k],side='right')) for k,E in enumerate(M['edges'])],1); s=T.Day(M,d,None,None,d1,d2).start(M['start']); s[l]+=np.mean([t.predict(C,raw_score=True) for t in tr],0); p=lambda v:1/(1+np.exp(-v))
    print(d,src,'|',same,'|',f'{df.max():.2e}','|',int((df>1e-3).sum()),'of',df.size,'|',f'{np.abs(p(zz)-p(s)).max():.2e}','|',f'{p(zz).max():.3f}',flush=True)
