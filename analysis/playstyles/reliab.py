import pandas as pd, numpy as np, json
d=pd.read_pickle('feat.pkl'); k=d[d.shot!='unknown']
cnt=k.groupby('hitter').match.nunique(); P=cnt[cnt>=4].index
def feats(s):
    b=s[(s.zone=='back')&~s.shot.str.contains('service')].shot.value_counts(normalize=True)
    f=s[(s.zone=='front')&s.prev1.isin(['net','cross net','short return'])].shot.value_counts(normalize=True)
    sd=s[s.dir.isin(['straight','cross'])]
    return dict(smash=b.get('smash',0),half_smash=b.get('half smash',0),drop=b.get('drop',0)+b.get('passive drop',0),clear=b.get('clear',0),
      net_reply=f.get('net',0)+f.get('cross net',0),push_kill=f.get('push',0)+f.get('net kill',0),lift_reply=f.get('lift',0),cross=(sd.dir=='cross').mean(),
      errors=100*(s.ending=='error').mean(),winners=100*(s.ending=='winner').mean(),short_serve=(s[s.ball_round==1].shot=='short service').mean())
rng=np.random.default_rng(0); R=[]
for rep in range(50):
    A,B={},{}
    for p in P:
        ms=np.array(k[k.hitter==p].match.unique(),dtype=object); rng.shuffle(ms); h=len(ms)//2
        A[p]=feats(k[(k.hitter==p)&k.match.isin(ms[:h])]); B[p]=feats(k[(k.hitter==p)&k.match.isin(ms[h:])])
    A,B=pd.DataFrame(A).T,pd.DataFrame(B).T
    R.append({c:np.corrcoef(A[c],B[c])[0,1] for c in A.columns})
R=pd.DataFrame(R).mean().round(2); print(len(P),'players'); print(R.sort_values())
json.dump({'n_players':int(len(P)),'r':R.to_dict()},open('reliab.json','w'))
