from lib import *; import warnings; warnings.filterwarnings('ignore')
BOWL=('bowl_','recent_bowl','ipl_bowl'); out=[]
for y in(2025,2026):
    for s in range(3):
        m,ck=load_model(y,s); E=Ed(y,ck); TR=Ed(y,ck,'train'); f=E.f; c={k:i for i,k in enumerate(E.cols)}; PE=E.sl['player_feature_columns'].stop; nm=E.cols[:PE]; vc=[i for i,k in enumerate(nm) if k.startswith('venue_')]
        U=~pd.Series(TR.key).duplicated().to_numpy(); P=TR.X[U]; Pf=TR.f[U].reset_index(drop=True); kk=(Pf.bowl_balls.fillna(0)>=300).to_numpy(); p=P[kk]; allc=[c[n] for n in nm if n.startswith(BOWL)]; msk=(f.bowl_balls.fillna(0)>=300).to_numpy()
        for v in ('with CAPE columns','without CAPE columns'):
            X0=E.X.copy()
            if v[4:7]=='out': m.load_state_dict(torch.load(f'{WORK}/fits/{y}_{s}_Home-venue fit.pt')); X0[:,vc]=0
            for kind in ('record','type and overs'):
                Z=[np.ones(len(p)),p[:,c['bowl_balls']]]; cols=allc
                if kind!='record': sh=[a for a in allc if 'share' in E.cols[a]]; cols=[a for a in allc if a not in sh]; Z+=[p[:,a] for a in sh]+[Pf.loc[kk,t].fillna(0).to_numpy(float) for t in('pace','finger_spin','wrist_spin')]
                Z=np.column_stack(Z); i=c['bowl_economy']; r=p[:,i]-Z@np.linalg.lstsq(Z,p[:,i],rcond=None)[0]; sl=r@p[:,cols]/(r@r); X=X0.copy(); X[:,cols]-=(r.std()*sl).astype(np.float32); d=(fwd(m,E,X)['mu_effective']-fwd(m,E,X0)['mu_effective'])[msk]; out.append(dict(net=v,kind=kind,y=y,s=s,pct=100*(np.exp(d.mean())-1),right=(d>0).mean()))
D=pd.DataFrame(out); print(D.groupby(['net','kind','y'])[['pct','right']].agg(['mean','min','max']).round(2).to_string())
D.to_csv(OUT+'/tables/economy_without_cape.csv',index=False)
