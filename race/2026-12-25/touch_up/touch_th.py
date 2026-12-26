# Touch-up for thunderstorms at 10, 12 and 14 days against ECMWF. Memory from our own forecasts of the test years (earlier ones were never saved), ending K evenings before each event.
import sys,os; sys.path.insert(0,'/home/claude/touch'); import touch as TU, numpy as np, pandas as pd
R=[]
for K in [int(x) for x in sys.argv[1].split(',')]:
    z=[np.load(f'/home/claude/touch/thunder_thunder_{K}_{L}.npz') for L in (2024,2025)]; g=lambda k:np.concatenate([q[k] for q in z]); date,si,y,yr,clim,p,e=g('date'),g('si'),g('y').astype(np.float32),g('yr'),g('clim').astype(float),g('OURS').astype(float),g('ECMWF_re-tuned').astype(float)
    G=TU.grids(date,si,y,p,clim.astype(np.float32)); R+=TU.race('Thunderstorms',K,'ECMWF',date,si,y,yr,clim,p,e,G,first=int(yr.min()))
pd.DataFrame(R).to_csv(f'/home/claude/touch/touch_thunder_{sys.argv[1].replace(",","_")}.csv',index=False)
