import pandas as pd, numpy as np, json
d=pd.read_pickle('feat.pkl')
TYPES=["short service","long service","net","short return","cross net","push","net kill","lift","long return","drive","driven flight","back-court drive","defensive return drive","clear","smash","half smash","drop","passive drop"]
cnt=d.hitter.value_counts(); P=cnt[cnt>=900].index.tolist()
print(len(P))
k=d[d.shot!='unknown']
out={}
def share(s,cats): 
    v=s.value_counts(normalize=True); return {c:round(float(v.get(c,0)),4) for c in cats}
BACK=['smash','half smash','drop','passive drop','clear','back-court drive']
FRONT=['net','cross net','push','net kill','lift']
NETPREV=['net','cross net','short return']
REPLY=['net','cross net','push','net kill','lift']
for p in P+['__ALL_M','__ALL_W']:
    if p=='__ALL_M': s=k[~k.women]; dd=d[~d.women]
    elif p=='__ALL_W': s=k[k.women]; dd=d[d.women]
    else: s=k[k.hitter==p]; dd=d[d.hitter==p]
    o={'n':int(len(dd)),'women':bool(dd.women.iloc[0]) if not p.startswith('__') else p=='__ALL_W'}
    o['matches']=int(dd.match.nunique())
    o['mix']=share(s.shot,TYPES)
    o['back']=share(s[(s.zone=='back')&~s.shot.str.contains('service')].shot,BACK)
    o['front']=share(s[(s.zone=='front')&s.prev1.isin(NETPREV)].shot,REPLY)  # reply to a net-type shot from the front
    sides=s[s.dir.isin(['straight','cross'])]
    o['cross']=round(float((sides.dir=='cross').mean()),4)
    o['cross_back']=round(float((sides[sides.zone=='back'].dir=='cross').mean()),4)
    o['cross_front']=round(float((sides[sides.zone=='front'].dir=='cross').mean()),4)
    attack=s.shot.isin(['smash','half smash','net kill'])
    o['attack']=round(float(attack.mean()),4)
    o['lift_rate']=round(float(s.shot.isin(['lift','long return']).mean()),4)
    sv=s[s.ball_round==1]; o['short_serve']=round(float((sv.shot=='short service').mean()),4)
    o['serve_win']=round(float(dd[dd.ball_round==1].hitter_wins.mean()),4)
    # receive: rallies where p hits stroke 2
    rv=s[(s.ball_round==2)&(s.prev1=='short service')]
    o['return_short']=share(rv.shot,['net','push','lift','net kill','cross net','drive'])
    o['receive_win']=round(float(dd[dd.ball_round==2].hitter_wins.mean()),4)
    # outcomes
    rallies=dd.groupby('rally_id').agg(rlen=('rlen','first'),win=('hitter_wins','first'))
    o['rally_win']=round(float(rallies.win.mean()),4); o['rally_len']=round(float(rallies.rlen.mean()),2)
    for nm,(a,b) in {'short':(1,6),'medium':(7,14),'long':(15,999)}.items():
        r=rallies[(rallies.rlen>=a)&(rallies.rlen<=b)]; o[f'win_{nm}']=round(float(r.win.mean()),4); o[f'n_{nm}']=int(len(r))
    o['winners_per100']=round(100*float((dd.ending=='winner').mean()),3)
    o['errors_per100']=round(100*float((dd.ending=='error').mean()),3)
    endings=dd[dd.is_last]; o['pts_won_by_winner']=round(float((endings.ending=='winner').sum()/max(1,len(rallies[rallies.win==1]))),4)
    # pressure
    for tag,m in {'normal':~dd.late_close,'clutch':dd.late_close}.items():
        x=dd[m]; xs=s[s.index.isin(x.index)]
        rr=x.groupby('rally_id').agg(win=('hitter_wins','first'),rlen=('rlen','first'))
        o[f'{tag}_n_rallies']=int(len(rr)); o[f'{tag}_win']=round(float(rr.win.mean()),4)
        o[f'{tag}_attack']=round(float(xs.shot.isin(['smash','half smash','net kill']).mean()),4)
        o[f'{tag}_err100']=round(100*float((x.ending=='error').mean()),3)
        o[f'{tag}_rlen']=round(float(rr.rlen.mean()),2)
        o[f'{tag}_lift']=round(float(xs.shot.isin(['lift','long return']).mean()),4)
    out[p]=o
json.dump(out,open('profiles.json','w'))
df=pd.DataFrame({p:{k:v for k,v in o.items() if not isinstance(v,dict)} for p,o in out.items()}).T
pd.set_option('display.width',250)
print(df[['n','matches','rally_win','attack','cross','short_serve','serve_win','rally_len','win_long','winners_per100','errors_per100','normal_win','clutch_win','clutch_n_rallies','normal_attack','clutch_attack','normal_err100','clutch_err100']].to_string())
