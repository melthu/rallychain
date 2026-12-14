import pandas as pd, numpy as np, json
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import linkage, fcluster
pr=json.load(open('profiles.json')); pdx=pd.read_json('predictability.json',orient='index')
v=pd.read_pickle('value.pkl')
rows={}
for p,o in pr.items():
    if p.startswith('__'): continue
    b,f=o['back'],o['front']
    rows[p]=dict(women=o['women'],smash=b['smash'],half_smash=b['half smash'],drop=b['drop']+b['passive drop'],clear=b['clear'],
      net_reply=f['net']+f['cross net'],push_kill=f['push']+f['net kill'],lift_reply=f['lift'],cross=o['cross'],
      rally_len=o['rally_len'],winners=o['winners_per100'],errors=o['errors_per100'],predictable=pdx.loc[p,'acc0'],short_serve=o['short_serve'])
X=pd.DataFrame(rows).T; X=X.astype({c:float for c in X.columns if c!='women'})
feat=['smash','half_smash','drop','clear','net_reply','push_kill','lift_reply','cross','rally_len','winners','errors','predictable']
Z=X[feat].groupby(X.women).transform(lambda s:(s-s.mean())/s.std())
pca=PCA(2).fit(Z); C=pca.transform(Z)
print('expl',pca.explained_variance_ratio_.round(3))
print(pd.DataFrame(pca.components_.T,index=feat,columns=['pc1','pc2']).round(2))
L=linkage(Z,'ward'); X['cluster']=fcluster(L,4,'maxclust')
X['pc1'],X['pc2']=C[:,0],C[:,1]
print(X.sort_values('cluster')[['women','cluster','pc1','pc2']+feat].round(3).to_string())
print(Z.groupby(X.cluster).mean().round(2).to_string())
# per-player shot value by family
fam={'smash':['smash'],'half smash':['half smash'],'drop':['drop','passive drop'],'clear':['clear'],'net':['net','cross net','short return'],'push/kill':['push','net kill'],'lift':['lift','long return'],'drive':['drive','back-court drive','defensive return drive','driven flight']}
inv={s:k for k,ss in fam.items() for s in ss}; v['fam']=v.shot.map(inv)
pv=v[v.hitter.isin(X.index)&v.fam.notna()].groupby(['hitter','fam']).agg(n=('dV','size'),dV=('dV','mean')).reset_index()
tot=v[v.hitter.isin(X.index)].groupby('hitter').dV.mean()*100
print(tot.sort_values().round(2))
fam_all=v[v.fam.notna()].groupby(['women','fam']).dV.agg(['mean','size']).round(4); print(fam_all)
X.to_json('clusters.json',orient='index'); pv.to_json('player_value.json',orient='records')
json.dump({'pca_load':pd.DataFrame(pca.components_.T,index=feat,columns=['pc1','pc2']).round(3).to_dict(),'expl':pca.explained_variance_ratio_.round(3).tolist(),'tot':tot.round(3).to_dict()},open('cluster_meta.json','w'))
