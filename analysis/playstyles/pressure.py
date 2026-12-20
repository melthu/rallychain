import pandas as pd, numpy as np, json
d=pd.read_pickle('feat.pkl'); d=d[d.shot!='unknown']
d['state']=np.select([d.game_pt_for&~d.game_pt_against, d.game_pt_against&~d.game_pt_for, d.late_close],['game point for hitter','facing game point','17+ and within 2'],'everything else')
def stats(x):
    r=x.groupby('rally_id').rlen.first()
    return pd.Series({'err100':100*(x.ending=='error').mean(),'win100':100*(x.ending=='winner').mean(),'attack':x.shot.isin(['smash','half smash','net kill']).mean()*100,
      'lift':x.shot.isin(['lift','long return']).mean()*100,'clear':(x.shot=='clear').mean()*100,'rlen':r.mean(),'n_strokes':len(x),'n_rallies':len(r)})
rng=np.random.default_rng(1); ms=d.match.unique(); out={}
for st in ['everything else','17+ and within 2','game point for hitter','facing game point']:
    x=d[d.state==st]; est=stats(x)
    boots=[]
    for b in range(200):
        pick=rng.choice(ms,len(ms)); bx=pd.concat([x[x.match==m] for m in pick]); boots.append(stats(bx))
    B=pd.DataFrame(boots); out[st]={k:[round(float(est[k]),3),round(float(B[k].quantile(.05)),3),round(float(B[k].quantile(.95)),3)] for k in est.index}
    print(st,out[st])
json.dump(out,open('pressure.json','w'))
