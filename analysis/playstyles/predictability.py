import os
import pandas as pd, numpy as np, lightgbm as lgb, json, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import log_loss
d=pd.read_pickle('feat.pkl')
folds=pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','splits','cv_folds.csv')).set_index('match').fold
d['fold']=d.match.map(folds); assert d.fold.notna().all()
g=d.groupby('rally_id')
flip=d.player_location_cy<480
def hp(cx,cy): return np.where(flip,350-cx,cx), np.where(flip,960-cy,cy)
d['px'],d['py']=hp(d.player_location_cx,d.player_location_cy)
d['ox'],d['oy']=hp(d.opponent_location_cx,d.opponent_location_cy)
d['hx'],d['hy']=hp(d.hit_cx,d.hit_cy)
d['prev3']=g.shot.shift(3).fillna('START')
d['plx'],d['ply']=hp(g.landing_cx.shift(1),g.landing_cy.shift(1))
for c in ['prev1','prev2','prev3','hitter','opponent']: d[c]=d[c].astype('category')
t=d[d.shot!='unknown'].copy()
classes=sorted(t.shot.unique()); y=t.shot.map({c:i for i,c in enumerate(classes)}).values
base=['prev1','prev2','prev3','px','py','ox','oy','hx','hy','plx','ply','ball_round','score_hitter','score_opponent']
res={}
for name,F in [('no_id',base),('with_id',base+['hitter','opponent'])]:
    Pm=np.zeros((len(t),len(classes)))
    for f in range(5):
        tr=(t.fold!=f).values; te=~tr
        m=lgb.LGBMClassifier(n_estimators=400,learning_rate=0.05,num_leaves=31,min_child_samples=40,subsample=0.8,subsample_freq=1,colsample_bytree=0.8,verbose=-1)
        m.fit(t[tr][F],y[tr]); Pm[te]=m.predict_proba(t[te][F])
    res[name]=Pm
    print(name,'top1',(Pm.argmax(1)==y).mean().round(4),'ll',round(log_loss(y,np.clip(Pm,1e-9,1)),4),flush=True)
t['ll0']=-np.log(np.clip(res['no_id'][np.arange(len(t)),y],1e-9,1)); t['ll1']=-np.log(np.clip(res['with_id'][np.arange(len(t)),y],1e-9,1))
t['acc0']=res['no_id'].argmax(1)==y; t['acc1']=res['with_id'].argmax(1)==y
# how much the player deviates: avg log-likelihood gain from knowing identity, per hitter
cnt=t.hitter.value_counts(); P=cnt[cnt>=900].index
s=t[t.hitter.isin(P)].groupby('hitter',observed=True).agg(n=('ll0','size'),acc0=('acc0','mean'),acc1=('acc1','mean'),ll0=('ll0','mean'),ll1=('ll1','mean'),matches=('match','nunique'))
s['id_gain']=s.ll0-s.ll1
# per-zone predictability
z=t.groupby('zone',observed=True).agg(acc=('acc0','mean'),ll=('ll0','mean'),n=('ll0','size'))
print(s.sort_values('acc0').round(3).to_string()); print(z.round(3))
s.round(4).to_json('predictability.json',orient='index')
json.dump({'overall':{k:{'top1':float((v.argmax(1)==y).mean()),'ll':float(log_loss(y,np.clip(v,1e-9,1)))} for k,v in res.items()},'zone':z.round(4).to_dict(orient='index')},open('pred_overall.json','w'))
np.save('P_noid.npy',res['no_id']); t[['rally_id','ball_round']].to_pickle('t_index.pkl')
