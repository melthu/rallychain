import os
import pandas as pd, numpy as np, lightgbm as lgb, json, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import roc_auc_score
d=pd.read_pickle('feat.pkl')
folds=pd.read_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..','splits','cv_folds.csv')).set_index('match').fold
d['fold']=d.match.map(folds)
g=d.groupby('rally_id')
flip=d.player_location_cy<480
def hp(cx,cy): return np.where(flip,350-cx,cx), np.where(flip,960-cy,cy)
d['px'],d['py']=hp(d.player_location_cx,d.player_location_cy)
d['ox'],d['oy']=hp(d.opponent_location_cx,d.opponent_location_cy)
d['hx'],d['hy']=hp(d.hit_cx,d.hit_cy)
d['prev3']=g.shot.shift(3).fillna('START')
d['plx'],d['ply']=hp(g.landing_cx.shift(1),g.landing_cy.shift(1))
d['pheight']=g.landing_height.shift(1)
for c in ['prev1','prev2','prev3']: d[c]=d[c].astype('category')
F=['prev1','prev2','prev3','px','py','ox','oy','hx','hy','plx','ply','pheight','ball_round','score_hitter','score_opponent']
y=d.hitter_wins.values; V=np.zeros(len(d))
for f in range(5):
    tr=(d.fold!=f).values; te=~tr
    m=lgb.LGBMClassifier(n_estimators=300,learning_rate=0.03,num_leaves=31,min_child_samples=80,verbose=-1).fit(d[tr][F],y[tr]); V[te]=m.predict_proba(d[te][F])[:,1]
d['V']=V
print('AUC',roc_auc_score(y,V))
d['to_end']=d.rlen-d.ball_round
for k in [0,1,2,3,5]: mk=d.to_end==k; print('strokes to end',k,round(roc_auc_score(y[mk],V[mk]),3))
# value after shot t = 1 - V(opponent's state at t+1); terminal: 1/0
nextV=g.V.shift(-1)
d['V_after']=np.where(d.is_last,d.hitter_wins.astype(float),1-nextV)
d['dV']=d.V_after-d.V
d.loc[d.shot=='unknown','dV']=np.nan
d[['rally_id','ball_round','hitter','shot','zone','dir','is_last','ending','V','V_after','dV','women','match']].to_pickle('value.pkl')
tab=d[d.shot!='unknown'].groupby('shot').agg(n=('dV','size'),dV=('dV','mean'),dV_cont=('dV',lambda x: x[~d.loc[x.index,'is_last']].mean()),term=('is_last','mean'))
print(tab.sort_values('dV').round(4).to_string())
