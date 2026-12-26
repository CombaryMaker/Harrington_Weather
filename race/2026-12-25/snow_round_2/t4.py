from eng import *
S=Pool([9,10,11,12,13],cols=36); le=[9,10,11,12]
X={K:np.c_[tuple(ecx(S.D[K].E,q) for q in range(6))+(S.D[K].lc,)].astype(np.float32) for K in S.LS}; Z=S.scale(X); del X
t=time.time(); S.show('ML sizes w1 tau99',S.run(Z,10,le,1.),le); print(round(time.time()-t),'s')
for w,tau,pen in ((2.,99,10),(3.,99,10),(2.,4,10),(2.,2,10),(2.,99,3),(2.,99,40),(2.,99,150)): S.show(f'ML sizes w{w} tau{tau} pen{pen}',S.run(Z,pen,le,w,tau),le)
S.show('ML sizes w2 tau99 slope free',S.run(Z,10,le,2.,99,slope=5),le); print(round(time.time()-t),'s')
