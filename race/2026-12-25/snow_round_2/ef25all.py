import sys,os; os.chdir('/home/claude/world'); sys.path.insert(0,'.'); LS=[int(x) for x in sys.argv[1].split(',')]; sys.argv=['x','2025-01-01','2025-01-01']
import ens_open as O,datetime as dtm,time; from concurrent.futures import ThreadPoolExecutor
pool=ThreadPoolExecutor(32); q=ThreadPoolExecutor(3); J=[dtm.date(2025,1,1)+dtm.timedelta(k) for k in range(365)]; J=[d for d in J if d.month in (10,11,12,1,2,3,4)]; t0=time.time(); n=0
for l in LS:
    h=24*(l-1)
    for d in J:
        f=f'ens/{d:%Y%m%d}_{l}.npz'
        if os.path.exists(f): continue
        R=d-dtm.timedelta(l-1)
        try: a,b,T=q.map(lambda x:O.field(R,*x,pool),((h+12,'tp'),(h+18,'tp'),(h+18,'2t')))
        except Exception as e: print('fail',d,l,str(e)[:80],flush=True); continue
        if a is None or b is None or len(a['na'])!=len(b['na']): print('missing',d,l,flush=True); continue
        O.save(f,b['na']-a['na'],T['na'] if T is not None and len(T['na'])==len(b['na']) else None); n+=1
        if n%20==1: print(d,l,n,round(time.time()-t0),'s',flush=True)
print('done')
