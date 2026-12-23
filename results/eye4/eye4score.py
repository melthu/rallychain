import sys,numpy as np,pandas as pd
S='/private/tmp/claude-501/s/362201318868/vis/eye4'; K=pd.read_csv(S+'/labels.csv'); K=K[K.t.isin(['pos','none'])]
K['grp']=np.where(K.view=='main','main_between',np.where(K.view=='side','side','closeup_other'))
for arg in sys.argv[1:]:
    lab,pat=arg.split(':',1); T={}; out=[]
    for r in K.itertuples():
        if r.name not in T: T[r.name]=pd.read_csv(pat.format(m=r.name)).set_index('Frame')
        t=T[r.name].loc[r.frame]; det=t.Visibility>0
        if r.t=='none': out.append((r.grp,'none','false' if det else 'ok'))
        else:
            x,y=map(float,r.sh.split(',')); out.append((r.grp,'pos','found' if det and np.hypot(t.X-x,t.Y-y)<=10 else ('wrong_spot' if det else 'missed')))
    D=pd.DataFrame(out,columns=['grp','t','res']); print(lab); print(pd.crosstab([D.grp,D.t],D.res).to_string())
