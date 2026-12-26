exec(open('t7.py').read().split("if __name__")[0]); import glob
PC=pickle.load(open(sorted(glob.glob(HERE+'P_C_base*'))[0],'rb'))
# station memory: seen against expected snow at each station in the years already forecast, all days together, only years before; nothing before 2019
def memory(K,tauS=4.):
    out=np.zeros((len(D[K].y),2),np.float32)
    for Yv in range(2020,2025):
        o,e=np.zeros(NS),np.zeros(NS)
        for k in le:
            m=np.isfinite(PC[k])&(D[k].yr<Yv); o+=np.bincount(D[k].si[m],D[k].y[m],NS)/len(le); e+=np.bincount(D[k].si[m],PC[k][m],NS)/len(le)
        a=np.log((o+tauS)/(e+tauS)); w=D[K].yr==Yv; out[w,0]=a[D[K].si[w]]; out[w,1]=out[w,0]*lg(D[K].E[w,1])
    return out
go('C + station memory',{K:memory(K) for K in LS},10)
def sect(K): 
    F=np.load(HERE+f'f{K}_2016.npz')['F'][:,:,58:82]; return np.nan_to_num(F[D[K].i,D[K].si].astype(np.float32))
go('C + superregions (snow share, 24 sectors)',{K:sect(K) for K in LS},100)
PG=pickle.load(open(sorted(glob.glob(HERE+"P_C___NOAA_s_ensemble.pkl"))[0],'rb'))
S.show("average of C and C + NOAA's ensemble",{K:sg((LG(PC[K])+LG(PG[K]))/2) for K in le},le)
