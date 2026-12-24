import sys,os,joblib,numpy as np,datetime as dtm
H='/home/claude/harrington_weather/pipeline'; sys.path.insert(0,H); import world_live as w
R='/home/claude/harrington_weather/models'; k=int(sys.argv[1]); c=joblib.load('/home/claude/world/frozen_final/world_snow5.check'); os.chdir('/tmp/rp'); out=[]
z=np.load('/home/claude/wx_long/saved/snow_d5.npz'); Z={(int(a),int(b)):(int(y),float(q)) for a,b,y,q in zip(z['date'],z['si'],z['y'],z['clim']) if a>=int(c['date'].min())}
import world_live
for d in np.unique(c['date'])[k::2]:
    D=dtm.date.fromordinal(int(d)); m=c['date']==d; s=c['si'][m]
    try: p,_,_=w.forecast(R,'snow5',D,'/home/claude/world/ens'); o,_,_=w.forecast('/tmp/new5/old','snow5',D,'/home/claude/world/ens')
    except (SystemExit,FileNotFoundError) as e: print(D,'skipped',str(e)[:80]); continue
    for i,r in zip(s,c['p'][m]):
        t=Z.get((int(d),int(i)))
        if t: out.append((d,i,p[i],o[i],r,*t))
np.save(f'/tmp/new5/full{k}.npy',np.array(out)); print('done',k,len(out))
