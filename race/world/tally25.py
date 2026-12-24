import pandas as pd,os
t=[0,0]; imp=[]
for tg in ('rain','snow'):
  for k in range(2,6):
    f=f'scores_grow25/{tg}_{k}.csv'
    if not os.path.exists(f): print('missing',f); continue
    q=pd.read_csv(f); old=pd.read_csv(f'scores/{tg}_{k}.csv')
    for p,g in q.groupby('period'):
      g=g.set_index('method'); a,e=g.loc['OURS'],g.loc['ECMWF ensemble re-tuned']; o=old[old.period==p]; o=o[o.method==o.chosen.iloc[0]].iloc[0]
      w=[a[m]>e[m] for m in ('accuracy','ranking','warnings')]; t[0]+=sum(w); t[1]+=3
      print(tg,k,p,'ours %.4f %.4f %.4f'%(a.accuracy,a.ranking,a.warnings),'| before %.4f %.4f %.4f'%(o.accuracy,o.ranking,o.warnings),'| ECMWF %.4f %.4f %.4f'%(e.accuracy,e.ranking,e.warnings),w if not all(w) else '')
print(t)
