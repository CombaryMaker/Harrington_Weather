exec(open('t8.py').read().split("go('C + station memory'")[0])
# strict: the memory stops on 18 December of the year before, so every evening in it was over before any forecast that uses it was issued
def memory(K,tauS=4.):
    out=np.zeros((len(D[K].y),2),np.float32)
    for Yv in range(2020,2025):
        o,e=np.zeros(NS),np.zeros(NS); end=dt.date(Yv-1,12,18).toordinal()
        for k in le:
            m=np.isfinite(PC[k])&(D[k].date<=end); o+=np.bincount(D[k].si[m],D[k].y[m],NS)/len(le); e+=np.bincount(D[k].si[m],PC[k][m],NS)/len(le)
        a=np.log((o+tauS)/(e+tauS)); w=D[K].yr==Yv; out[w,0]=a[D[K].si[w]]; out[w,1]=out[w,0]*lg(D[K].E[w,1])
    return out
M={K:memory(K) for K in LS}; A=go('D = C + station memory, strict end date',M,10)
G=center({K:gefs(K) for K in LS}); B=go("D + NOAA's ensemble",{K:np.c_[M[K],G[K]] for K in LS},10)
S.show("E = average of D and D + NOAA's ensemble",{K:sg((LG(A[K])+LG(B[K]))/2) for K in le},le)
