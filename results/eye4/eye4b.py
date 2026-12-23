# Blind no-shuttle eye set: random frames from the 2 held-out matches, 3 strata, no tracker output drawn.
import sys, numpy as np, pandas as pd, cv2
R='/Users/melthu/code/rallychain'; sys.path.insert(0,R); sys.path.insert(0,R+'/perception')
from rallychain.data import load_strokes
import framefeat
S='/private/tmp/claude-501/s/362201318868/vis'; O=S+'/eye4'; rng=np.random.default_rng(5)
d=load_strokes(); rows=[]
for m in ['viktoraxelsenshiyuqiallenglandopen2020quarterfinals','ratchanokintanonpusarlavsindhutoyotathailandopen2021quarterfinals']:
    fm=pd.read_csv(f'{R}/data/work/{m}/framemap.csv'); sc=np.load(f'{S}/scene_{m}.npy'); n=min(len(fm),len(sc)); r,o=framefeat.clock(m)
    idx=pd.Series(np.arange(len(fm)),index=fm.src_frame.values); idx=idx[~idx.index.duplicated()]
    g=d[d.match==m]; g=g.assign(i=idx.reindex((g.frame_num*r).round().astype(int)+o).values).dropna(subset=['i'])
    seg=(fm.set*1000+fm.rally).values[:n]; live=np.zeros(n,bool); dead=np.zeros(n,bool)
    for (s_,ra),gg in g.groupby(['set','rally']):
        a,b=int(gg.i.min()),int(gg.i.max()); live[max(0,a-10):min(n,b+50)]=True
    main=sc[:n]>=0.85
    # main-camera dead time: main camera, in a clip segment that holds a labelled rally, outside [first-10, last+50]
    segs_with=set(seg[live])
    for k in range(n): dead[k]= main[k] and not live[k] and seg[k] in segs_with
    off_live=(~main)&live; off_dead=(~main)&(~live)
    ok=lambda a: np.where(a)[0][(np.where(a)[0]>10)&(np.where(a)[0]<n-10)]
    for lab,a,k in [('off_dead',off_dead,40),('off_live',off_live,35)]:
        for f in rng.choice(ok(a),k,replace=False): rows.append((m,int(f),lab))
K=pd.DataFrame(rows,columns=['name','frame','stratum']).sample(frac=1,random_state=4).reset_index(drop=True); K.insert(0,'id',range(len(K)))
K['id']=K.id+180; old=pd.read_csv(O+'/key.csv'); K=K[~K.set_index(['name','frame']).index.isin(old.set_index(['name','frame']).index)]; pd.concat([old,K]).to_csv(O+'/key.csv',index=False); print(K.stratum.value_counts().to_dict())
def grid(im,full=True):
    h,w=im.shape[:2]; s=w/1280
    for x in range(160,1280,160): cv2.line(im,(int(x*s),0),(int(x*s),h),(0,200,200),1); cv2.putText(im,str(x),(int(x*s)+2,12),0,0.35,(0,255,255),1)
    for y in range(160,720,160): cv2.line(im,(0,int(y*s)),(w,int(y*s)),(0,200,200),1); cv2.putText(im,str(y),(2,int(y*s)-2),0,0.35,(0,255,255),1)
    return im
for m,gk in K.groupby('name'):
    need={f+dd for f in gk.frame for dd in range(-9,10)}; cap=cv2.VideoCapture(f'{S}/dl/{m}/{m}/{m}/rallies.mp4'); k=0; F={}
    while k<=max(need) and cap.grab():
        if k in need: F[k]=cv2.cvtColor(cap.retrieve()[1],cv2.COLOR_BGR2RGB)[:,:,::-1]
        k+=1
    for r in gk.itertuples():
        G=lambda t: cv2.cvtColor(F[t],cv2.COLOR_BGR2GRAY).astype(int)
        mot=lambda t: cv2.cvtColor(np.clip(np.minimum(abs(G(t)-G(t-1)),abs(G(t+1)-G(t)))*4,0,255).astype(np.uint8),cv2.COLOR_GRAY2BGR)
        cv2.imwrite(f'{O}/{r.id:03d}_f.jpg',grid(F[r.frame].copy())); cv2.imwrite(f'{O}/{r.id:03d}_m.jpg',grid(mot(r.frame)))
        P=[];Q=[]
        for dd in range(-8,9,2):
            a=cv2.resize(F[r.frame+dd],(640,360)); b=cv2.resize(mot(r.frame+dd),(640,360))
            for im in (a,b): grid(im); cv2.putText(im,f't{dd:+d}',(560,350),0,0.7,(0,0,255) if dd==0 else (255,255,255),2)
            P.append(a); Q.append(b)
        cv2.imwrite(f'{O}/{r.id:03d}_seq.jpg',np.vstack([np.hstack(P[i:i+3]) for i in (0,3,6)])); cv2.imwrite(f'{O}/{r.id:03d}_seqm.jpg',np.vstack([np.hstack(Q[i:i+3]) for i in (0,3,6)]))
print('done')
