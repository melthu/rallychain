import os
import pandas as pd, numpy as np, sys
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','..'))
from rallychain.data import WOMEN
d=pd.read_pickle('dev.pkl')
U=0.0203  # m per court unit (y); x: 6.1/300
bottom=d.player_location_cy>480
hy=d.hit_cy.where(d.hit_cy.notna(), d.player_location_cy)
hx=d.hit_cx.where(d.hit_cx.notna(), d.player_location_cx)
d['depth']=(hy-480).abs()*U          # hitter's distance from net (m)
d['zone']=pd.cut(d.depth,[-1,2.2,4.4,99],labels=['front','mid','back'])
lane=lambda x: pd.cut(x,[-999,125,225,999],labels=[0,1,2]).astype(float)
hl,ll=lane(hx),lane(d.landing_cx)
d['dir']=np.select([hl.isna()|ll.isna(), (hl==1)|(ll==1)&(hl==1), (hl==ll), (ll==1), (hl!=ll)],['?','mid','straight','to middle','cross'],'?')
# landing depth on receiver side
d['land_depth']=(d.landing_cy-480).abs()*U
# rally outcome
last=d.groupby('rally_id').tail(1)
win_side=last.set_index('rally_id').getpoint_player
nameA=last.set_index('rally_id').name_A; nameB=last.set_index('rally_id').name_B
rw=pd.Series(np.where(win_side=='A',nameA,np.where(win_side=='B',nameB,None)),index=win_side.index)
d['rally_winner']=d.rally_id.map(rw)
d=d[d.rally_winner.notna()].copy()
d['hitter_wins']=(d.rally_winner==d.hitter).astype(int)
g=d.groupby('rally_id')
d['rlen']=g.ball_round.transform('max')
d['is_last']=d.ball_round==d.rlen
d['prev1']=g.shot.shift(1).fillna('START'); d['prev2']=g.shot.shift(2).fillna('START')
d['ending']=np.where(~d.is_last,'',np.where(d.hitter_wins==1,'winner','error'))
d['women']=d.hitter.isin(WOMEN)
d['lead']=d.score_hitter-d.score_opponent
d['late_close']=(np.maximum(d.score_hitter,d.score_opponent)>=17)&(d.lead.abs()<=2)
d['game_pt_for']=(d.score_hitter>=20)&(d.lead>=1)|(d.score_hitter==29)
d['game_pt_against']=(d.score_opponent>=20)&(d.lead<=-1)|(d.score_opponent==29)
d.to_pickle('feat.pkl')
print(len(d), d.rally_id.nunique()); print(d.zone.value_counts()); print(d.dir.value_counts()); print(d.late_close.mean(), d.ending.value_counts())
print(pd.crosstab(d.shot,d.zone,normalize='index').round(2))
