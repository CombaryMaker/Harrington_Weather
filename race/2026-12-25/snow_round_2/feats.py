# Station features from ECMWF's ensemble for snow round 2: sizes (Complexity), multi-gradient, tilted fronts, superregions. Usage: python3 feats.py LEAD YEARS(2016-2024|2025). Michael Hugh Harrington. Patent Pending.
import numpy as np,pandas as pd,cv2,glob,sys,os,datetime as dt,scipy.sparse as sp
L=int(sys.argv[1]); y0,y1=(int(v) for v in (sys.argv[2].split('-')*2)[:2]); os.chdir('/home/claude/world'); ST=pd.read_csv('../rrfs/stations.csv'); la,lo=ST.lat.values,ST.lon.values; NS=len(ST)
J=np.clip(np.round((la-24)/.25).astype(int),0,104); I=np.clip(np.round((lo+126)/.25).astype(int),0,240); GLA=24+.25*np.arange(105); GLO=-126+.25*np.arange(241); A,O=np.meshgrid(np.radians(GLA),np.radians(GLO),indexing='ij'); A,O=A.ravel(),O.ravel()
r,c,v=[],[],[]; n=0
for s in range(NS):
    p,q=np.radians(la[s]),np.radians(lo[s]); d=3959*2*np.arcsin(np.sqrt(np.clip(np.sin((A-p)/2)**2+np.cos(p)*np.cos(A)*np.sin((O-q)/2)**2,0,1))); b=np.degrees(np.arctan2(np.sin(O-q)*np.cos(A),np.cos(p)*np.sin(A)-np.sin(p)*np.cos(A)*np.cos(O-q)))%360; sec=np.round(b/45).astype(int)%8; w=np.cos(A)
    for k,(a_,b_) in enumerate(((60,200),(200,450),(450,800))):
        for e in range(8):
            m=np.nonzero((d>a_)&(d<=b_)&(sec==e))[0]
            if len(m)>=10: r.append(np.full(len(m),n)); c.append(m); v.append(w[m]/w[m].sum())
            n+=1
SEC=sp.csr_matrix((np.concatenate(v),(np.concatenate(r),np.concatenate(c))),shape=(n,len(A)),dtype=np.float32); has=np.asarray(SEC.sum(1)).ravel()>0
def bar(ang,Lg=33,Wd=5):
    k=np.zeros((35,35),np.float32); yy,xx=np.mgrid[-17:18,-17:18]; xx=xx*.77; t=np.radians(ang); al=xx*np.cos(t)+yy*np.sin(t); ac=-xx*np.sin(t)+yy*np.cos(t); k[(np.abs(al)<=Lg/2*.85)&(np.abs(ac)<=Wd/2)]=1; return k/k.sum()
K=[bar(a) for a in np.arange(0,180,22.5)]; box=lambda f,q:cv2.blur(f,(q,q),borderType=cv2.BORDER_REPLICATE) if q>1 else f; SZ=(1,3,5,9,17,33)
D,F=[],[]; fs=sorted(f for f in glob.glob(f'ens/*_{L}.npz') if y0<=int(f[4:8])<=y1 and int(f[8:10]) in (10,11,12,1,2,3,4))
for f in fs:
    z=np.load(f)
    if 'na_s' not in z.files: continue
    m=float(z['members']) if 'members' in z.files else 50.; g=[np.ascontiguousarray(x,np.float32) for x in (z['na_s']/m,z['na_n'][2]/m,z['na_n'][0]/m,z['na_n'][3]/m,np.log1p(z['na_m'][0]/100.),z['na_t']/100.-273.15)]; X=[]
    for x in g: X+=[box(x,q)[J,I] for q in SZ]                                                    # 0-35 sizes
    S,P,T=g[0],g[1],g[5]
    for q in (5,17):                                                                               # 36-49 gradients
        t,s=box(T,q),box(S,q); ty,tx=np.gradient(t); sy,sx=np.gradient(s); tx,sx=tx/.77,sx/.77; X+=[np.hypot(tx,ty)[J,I],(ty)[J,I],(tx)[J,I],np.hypot(sx,sy)[J,I],sy[J,I],sx[J,I],(tx*sx+ty*sy)[J,I]]
    t=box(T,17); ty,tx=np.gradient(t); ang=(np.degrees(np.arctan2(ty,tx/.77))+90)%180; ix=np.round(ang/22.5).astype(int)%8; jj=np.arange(NS)
    for x in (S,P):                                                                                # 50-57 tilted fronts: along the front, across it, best and worst tilt
        B=np.stack([cv2.filter2D(x,-1,k,borderType=cv2.BORDER_REPLICATE)[J,I] for k in K]); i0=ix[J,I]; X+=[B[i0,jj],B[(i0+4)%8,jj],B.max(0),B.min(0)]
    for x in (S,P,T):                                                                              # 58-129 superregions, there minus here
        w=SEC@x.ravel(); here=np.repeat(box(x,3)[J,I],24); X+=list(np.where(has,w-here,0).reshape(NS,24).T)
    F.append(np.stack(X,1).astype(np.float16)); D.append(dt.date(int(f[4:8]),int(f[8:10]),int(f[10:12])).toordinal())
np.savez(f'/home/claude/snowlab/f{L}_{y0}.npz',date=np.array(D),F=np.array(F)); print(L,np.array(F).shape,flush=True)
