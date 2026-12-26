import sys,os,time,datetime as dtm,numpy as np; KIND,K_,N_=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); os.chdir('/home/claude/world'); sys.path.insert(0,'.'); sys.argv=['x','0','1']
import gefs as G,eccodes; from concurrent.futures import ThreadPoolExecutor; from scipy.ndimage import uniform_filter
V=[('TMP','2 m'),('RH','2 m'),('UGRD','10 m'),('VGRD','10 m'),('TMAX','2 m'),('TMIN','2 m')]; HR=(6,12) if KIND=='pm' else (18,24); OUT=f'/home/claude/losses/g45_{KIND}'; os.makedirs(OUT,exist_ok=True)
def one(a):
    d,l,w,h0=a; h=h0+24*(l-1); u=f'https://noaa-gefs-pds.s3.amazonaws.com/gefs.{d:%Y%m%d}/12/atmos/pgrb2ap5/{w}.t12z.pgrb2a.0p50.f{h:03d}'; out=np.full((len(V),2,len(G.ST)),np.nan,np.float32)
    i=G.get(u+'.idx')
    if i is None: return out
    L=[x.split(':') for x in i.decode().strip().split('\n')]
    for q,(n,lv) in enumerate(V):
        k=[k for k,x in enumerate(L) if len(x)>5 and x[3]==n and x[4].startswith(lv)]
        if not k: continue
        m=G.get(u,int(L[k[0]][1]),int(L[k[0]+1][1])-1 if k[0]+1<len(L) else ''); g=eccodes.codes_new_from_message(m); v=eccodes.codes_get_values(g).reshape(361,720).astype(np.float32); eccodes.codes_release(g)
        for z,s in enumerate((1,3)): out[q,z]=(uniform_filter(v,s,mode=('nearest','wrap')) if s>1 else v)[G.J,G.I]
    return out
MO=(5,6,7,8,9) if KIND=='pm' else (10,11,12,1,2,3,4); D=[dtm.date(2021,1,1)+dtm.timedelta(k) for k in range(-8,1826)]; D=[d for d in D if any((d+dtm.timedelta(b)).month in MO for b in (3,4)) and d<=dtm.date(2025,12,31)][::-1][K_::N_]; ex=ThreadPoolExecutor(20); t0=time.time(); n=0
for d in D:
    f=f'{OUT}/{d:%Y%m%d}.npy'
    if os.path.exists(f): continue
    J=[(d,l,w,h) for l in (4,5) for w in ('geavg','gespr') for h in HR]; X=list(ex.map(one,J)); np.save(f,np.stack(X).reshape(2,2,2,len(V),2,-1)); n+=1
    if n%50==1: print(d,n,'of',len(D),round(time.time()-t0),'s','nan %.2f'%np.isnan(np.stack(X)).mean(),flush=True)
print('done')
