import pandas as pd, numpy as np, json, glob, os
CODE='\n\n'.join(f'# ==== {f} ====\n'+open(f).read() for f in ['build.py','profile.py','predictability.py','value.py','cluster.py','reliab.py','pressure.py','grids.py','export.py'])
pr=json.load(open('profiles.json')); cl=pd.read_json('clusters.json',orient='index'); pdx=pd.read_json('predictability.json',orient='index')
meta=json.load(open('cluster_meta.json')); v=pd.read_pickle('value.pkl')
CN={1:'Pace & pressure',2:'Control & reset',3:'Long-rally grinders',4:'Net & full smash'}
SHORT={'Viktor AXELSEN':'Axelsen','CHOU Tien Chen':'Chou Tien Chen','An Se Young':'An Se Young','Kento MOMOTA':'Momota','LEE Zii Jia':'Lee Zii Jia','NG Ka Long Angus':'Angus Ng','Jonatan CHRISTIE':'Christie','Anders ANTONSEN':'Antonsen','Anthony Sinisuka GINTING':'Ginting','CHEN Yufei':'Chen Yufei','PUSARLA V. Sindhu':'Sindhu','Akane YAMAGUCHI':'Yamaguchi','Lakshya SEN':'Lakshya Sen','Carolina MARIN':'Marin','HE Bingjiao':'He Bingjiao','Pornpawee CHOCHUWONG':'Pornpawee','Ratchanok INTANON':'Ratchanok','Hans-Kristian Solberg VITTINGHUS':'Vittinghus','Supanida KATETHONG':'Supanida','CHEN Long':'Chen Long','Kunlavut VITIDSARN':'Kunlavut','Busanan ONGBAMRUNGPHAN':'Busanan','LI Shi Feng':'Li Shi Feng','ZHAO Jun Peng':'Zhao Jun Peng','LEE Cheuk Yiu':'Lee Cheuk Yiu','Chico Aura DWI WARDOYO':'Chico','KIDAMBI Srikanth':'Srikanth'}
def shortname(p): return SHORT[p]
rows=[]
for p,o in pr.items():
    if p.startswith('__'): continue
    c=cl.loc[p]; b,f=o['back'],o['front']
    rows.append(dict(player=p,short=shortname(p) if p!='An Se Young' else 'An Se Young',tour='Women' if o['women'] else 'Men',matches=o['matches'],strokes=o['n'],
      style=CN[int(c.cluster)],pc1=round(float(c.pc1),3),pc2=round(float(c.pc2),3),
      back_smash=b['smash'],back_half_smash=b['half smash'],back_drop=round(b['drop']+b['passive drop'],4),back_clear=b['clear'],back_drive=b['back-court drive'],
      reply_net=round(f['net']+f['cross net'],4),reply_push_kill=round(f['push']+f['net kill'],4),reply_lift=f['lift'],
      cross_share=o['cross'],attack_share=o['attack'],short_serve_share=o['short_serve'],serve_win=o['serve_win'],receive_win=o['receive_win'],
      rally_win=o['rally_win'],rally_len=o['rally_len'],win_long=o['win_long'],winners_per100=o['winners_per100'],errors_per100=o['errors_per100'],
      top1_no_id=round(float(pdx.loc[p,'acc0']),4),value_per100=round(float(meta['tot'][p]),3)))
P=pd.DataFrame(rows).sort_values('strokes',ascending=False)
P.to_json('out/players.json',orient='records')
# league
L=[]
for key,lab in [('__ALL_M','Men'),('__ALL_W','Women')]:
    o=pr[key]; b,f=o['back'],o['front']
    L.append(dict(tour=lab,strokes=o['n'],matches=o['matches'],back_smash=b['smash'],back_half_smash=b['half smash'],back_drop=round(b['drop']+b['passive drop'],4),back_clear=b['clear'],back_drive=b['back-court drive'],
      reply_net=round(f['net']+f['cross net'],4),reply_push_kill=round(f['push']+f['net kill'],4),reply_lift=f['lift'],cross_share=o['cross'],attack_share=o['attack'],short_serve_share=o['short_serve'],rally_len=o['rally_len'],winners_per100=o['winners_per100'],errors_per100=o['errors_per100']))
pd.DataFrame(L).to_json('out/tour_average.json',orient='records')
# pressure
pz=json.load(open('pressure.json')); R=[]
lab={'err100':'Errors per 100 shots','rlen':'Rally length (shots)','attack':'Attacking shots per 100','clear':'Clears per 100'}
for st,o in pz.items():
    for k,l in lab.items(): R.append(dict(situation=st,metric=l,value=o[k][0],low=o[k][1],high=o[k][2]))
pd.DataFrame(R).to_json('out/pressure.json',orient='records')
# shot value
t=v[v.shot!='unknown']
sv=t.groupby('shot').agg(shots=('dV','size'),value_per100=('dV','mean'),ends_rally=('is_last','mean')).reset_index()
sv['value_per100']=(sv.value_per100*100).round(2); sv['ends_rally']=sv.ends_rally.round(4)
sv[sv.shots>=300].sort_values('value_per100').to_json('out/shot_value.json',orient='records')
# predictability
po=json.load(open('pred_overall.json'))
pd.DataFrame([dict(model='Without player names',top1=round(po['overall']['no_id']['top1'],4),log_loss=round(po['overall']['no_id']['ll'],4)),
              dict(model='With player names (raw categories)',top1=round(po['overall']['with_id']['top1'],4),log_loss=round(po['overall']['with_id']['ll'],4))]).to_json('out/predict_overall.json',orient='records')
pd.DataFrame([dict(zone={'front':'Front court','mid':'Mid court','back':'Back court'}[z],top1=round(o['acc'],4),shots=o['n']) for z,o in po['zone'].items()]).to_json('out/predict_zone.json',orient='records')
# grids long
g=json.load(open('grids.json')); G=[]
for p,h in g.items():
    for r in range(5):
        for c in range(4): G.append(dict(player='Tour average' if p=='__ALL' else p,depth_row=r,lane=c,share=h[r][c]))
pd.DataFrame(G).to_json('out/landing_grid.json',orient='records')
rel=json.load(open('reliab.json'))
NM={'smash':'Back court: smash','half_smash':'Back court: half smash','drop':'Back court: drop','clear':'Back court: clear','net_reply':'Net reply: net','push_kill':'Net reply: push/kill','lift_reply':'Net reply: lift','cross':'Cross-court share','errors':'Errors per 100','winners':'Winners per 100','short_serve':'Short-serve share'}
pd.DataFrame([dict(measure=NM[k],r=round(x,3)) for k,x in rel['r'].items()]).sort_values('r').to_json('out/reliability.json',orient='records')
print(P[['short','style']].to_string()); print(open('out/shot_value.json').read()[:300])

for f in glob.glob('out/*.json'):
    rows=json.load(open(f))
    if isinstance(rows,dict): continue
    json.dump({'rows':rows,'meta':[{'label':'Input','value':'ShuttleSet + ShuttleSet22, 80 development matches (locked 14-match test set excluded)'},{'label':'analysis code','value':CODE,'type':'code','lang':'python'}]},open(f,'w'))
