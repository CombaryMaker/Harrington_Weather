# Every individual forecast behind the races, packed small: 32-bit numbers, compressed. Nothing dropped; float64 is rounded to float32.
import numpy as np,glob,os,sys
O='/mnt/user-data/outputs/raw/'; H='/home/claude/'; G={'days_1-5_snow_rain_current':'world/scores/*.npz','days_2-5_snow_rain_final':'world/scores_final/*.npz','days_10-12_cold_snow':'world/scores_long2/*.npz','days_2-5_all_types':'wx_long/fin/*.npz','days_1-3_first_races':'reltest/saved/*day[123].npz','hail_wind':'sev/final_*.npz','tornado':'torn/final_*.npz','losses_pass_25dec':'losses/*.npz','cold_fair':'world/scores_coldfair/*.npz','night_types_1day':'wx5/*saved*.npz'}
for n,g in G.items():
    for f in sorted(glob.glob(H+g)):
        o=O+n+'__'+os.path.basename(f)
        if os.path.exists(o): continue
        try:
            z=np.load(f,allow_pickle=False); d={k:(z[k].astype(np.float32) if z[k].dtype==np.float64 else z[k]) for k in z.files}
        except Exception as e: print('skip',f,e); continue
        np.savez_compressed(o,**d); s=os.path.getsize(o)/1e6
        if s>24:
            os.remove(o); ks=list(d); size=lambda k:d[k].nbytes; parts=[[]]; t=0; lim=s and sum(map(size,ks))/ (s/18)
            for k in ks:
                if t+size(k)>lim and parts[-1]: parts.append([]); t=0
                parts[-1].append(k); t+=size(k)
            for i,p in enumerate(parts): np.savez_compressed(o[:-4]+f'_part{i+1}.npz',**{k:d[k] for k in p})
print('done')
