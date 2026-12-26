# Touch-up for heavy snow, 1 and 2 days, against the National Blend. Memory from our own heavy-snow forecasts (they start in 2022).
import sys; sys.path.insert(0,'/home/claude/touch'); import touch as TU, numpy as np, pandas as pd
R=[]
for K in (1,2):
    z=np.load(f'/home/claude/losses/heavy_snow_{K}.npz'); p=z['OURS_25_December'].astype(float); g=TU.grids(z['date'],z['si'],z['y'].astype(np.float32),p,z['clim'].astype(np.float32)); R+=TU.race('Heavy snow',K,'NOAA National Blend',z['date'],z['si'],z['y'],z['yr'],z['clim'].astype(float),p,z['National_Blend_re-tuned'].astype(float),g)
pd.DataFrame(R).to_csv('/home/claude/touch/touch_heavysnow.csv',index=False)
