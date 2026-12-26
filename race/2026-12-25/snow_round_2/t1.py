from lab import *; import sys
Y=range(2019,2025); LS=[9,10,11,12]
for K in LS:
    t=time.time(); D=Day(K); o=opponent(D,Y); m0=np.isfinite(o); bs=1-((o[m0]-D.y[m0])**2).sum()/((D.clim[m0]-D.y[m0])**2).sum(); print(f'== day {K}: rows {m0.sum()} events {int(D.y[m0].sum())} evenings {len(np.unique(D.date[m0]))} ECMWF accuracy {bs:.4f}',flush=True)
    base=np.c_[ecx(D.E,0),D.lc]; T={}
    T['ECMWF inputs, stronger penalty']=(base,30); T['+ sizes']=(np.c_[tuple(ecx(D.E,q) for q in range(6))+(D.lc,)],30); T['one size 3']=(np.c_[ecx(D.E,1),D.lc],5); T['one size 5']=(np.c_[ecx(D.E,2),D.lc],5); T['sizes 1,5,17']=(np.c_[ecx(D.E,0),ecx(D.E,2),ecx(D.E,4),D.lc],30)
    geo=np.c_[ST.elev.values[D.si]/1000,ST.lat.values[D.si],ST.lon.values[D.si],np.cos(D.mon/6*np.pi),np.sin(D.mon/6*np.pi)]; T['+ place, height, season']=(np.c_[base,geo],10)
    T['+ gradients']=(np.c_[base,D.E[:,36:50]],30); T['+ tilted']=(np.c_[base,lg(D.E[:,50:58])],30); T['+ superregions']=(np.c_[base,D.E[:,58:130]],100)
    for n,(X,pen) in T.items():
        p=walk(X.astype(np.float32),D,Y,pen); m=m0&np.isfinite(p); g,r=gain(p,o,D,m),redraw(p,o,D,m); print(f'  {n:34s} {g:+.2f}%  ahead {r:.0f}%',flush=True); note('t1 '+n,K,g,r)
    print(round(time.time()-t),'s')
