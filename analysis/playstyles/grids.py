import pandas as pd, numpy as np, json
d=pd.read_pickle('feat.pkl'); d=d[(d.shot!='unknown')&(d.ball_round>1)&d.landing_cx.notna()]
top=d.player_location_cy<480
lx=np.where(top,350-d.landing_cx,d.landing_cx); ly=np.where(top,960-d.landing_cy,d.landing_cy)
# opponent half: y in 150..480 ; cols 4 across 25..325, rows 5 from net(480) to back(150)
ok=(ly>=140)&(ly<=490)&(lx>=15)&(lx<=335)
d=d[ok].copy(); lx=lx[ok]; ly=ly[ok]
d['gc']=np.clip(((lx-25)/75).astype(int),0,3); d['gr']=np.clip(((480-ly)/66).astype(int),0,4)
def grid(x):
    h=np.zeros((5,4)); 
    for (r,c),n in x.groupby(['gr','gc']).size().items(): h[r,c]=n
    return (h/h.sum()).round(4).tolist()
cnt=d.hitter.value_counts(); P=cnt[cnt>=800].index
out={'__ALL':grid(d)}
for p in P: out[p]=grid(d[d.hitter==p])
json.dump(out,open('grids.json','w')); print(np.array(out['__ALL']))
