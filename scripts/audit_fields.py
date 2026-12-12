import sys; sys.path.insert(0,'.')
from rallychain.data import load_strokes as load
import pandas as pd, numpy as np
d=load()
print(d.shape, d.match.nunique())
g=d.groupby('rally_id')
d['is_last']=g.ball_round.transform('max')==d.ball_round
nx=g.shift(-1)
for c in ['server','hit_height','landing_height','aroundhead','backhand','flaw','db','win_reason','lose_reason','getpoint_player','hit_area','landing_area']:
    v=d[c]; print(f'\n== {c}: null {v.isna().mean():.3f}; values', v.value_counts(dropna=False).head(8).to_dict())
    print('   last-stroke vs not, non-null rate:', v[d.is_last].notna().mean().round(3), v[~d.is_last].notna().mean().round(3))
print('\nserver by position:'); print(pd.crosstab(d.server, np.where(d.ball_round==1,'first',np.where(d.is_last,'last','mid'))))
ok=nx.hit_x.notna()&d.landing_x.notna()
print('\nhit_xy(t+1)==landing_xy(t):', ((nx.hit_x==d.landing_x)&(nx.hit_y==d.landing_y))[ok].mean().round(3))
ok=nx.hit_height.notna()&d.landing_height.notna()
print('hit_height(t+1)==landing_height(t):',(nx.hit_height==d.landing_height)[ok].mean().round(3))
print('hit_area(t+1)==landing_area(t):',(nx.hit_area.astype(str)==d.landing_area.astype(str))[nx.hit_area.notna()].mean().round(3))
# player location of t+1 vs landing of t
dd=np.hypot(nx.player_location_cx-d.landing_cx, nx.player_location_cy-d.landing_cy)
print('dist hitter pos(t+1) to landing(t), court units median:', np.nanmedian(dd).round(1))
# opponent_location(t) vs player_location(t+1)
dd=np.hypot(nx.player_location_cx-d.opponent_location_cx, nx.player_location_cy-d.opponent_location_cy)
print('dist opp pos(t) to hitter pos(t+1) median:', np.nanmedian(dd).round(1))
# per-field info about the target type: conditional-entropy drop (bits) of target type given field (binned)
from sklearn.metrics import mutual_info_score
d['y']=d.type
tg=d[d.ball_round>1]
def binned(s):
    if s.dtype.kind in 'fi' and s.nunique()>12: return pd.qcut(s,10,duplicates='drop').astype(str)
    return s.astype(str)
def binned2(s):
    s=s.copy()
    if s.dtype.kind in 'fi' and s.nunique()>12: return pd.qcut(s,10,duplicates='drop').astype(str).fillna('na')
    return s.astype(str)
print('\nMI(target type; field of the TARGET row) in nats; H(type)=', round(mutual_info_score(pd.factorize(tg.y)[0],pd.factorize(tg.y)[0]),3))
for c in ['aroundhead','backhand','hit_height','landing_height','hit_area','landing_area','landing_cx','landing_cy','player_location_cx','player_location_cy','opponent_location_cx','opponent_location_cy','player_location_area','flaw','db','server','time','frame_num','roundscore_A','roundscore_B','player','ball_round','rally']:
    print(f'  {c:24s} {mutual_info_score(pd.factorize(tg.y)[0], pd.factorize(binned2(tg[c]))[0]):.3f}')
pv=g.shift(1).loc[tg.index]
print('reference: MI with PREVIOUS stroke type', round(mutual_info_score(pd.factorize(tg.y)[0],pd.factorize(pv.type.astype(str))[0]),3))
