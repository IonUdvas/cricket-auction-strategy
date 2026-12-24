from lib import *; import warnings; warnings.filterwarnings('ignore')
BAT,BOWL=('bat_','recent_bat','ipl_bat'),('bowl_','recent_bowl','ipl_bowl'); out=[]; cor=[]
for y in(2025,2026):
    for s in range(3):
        m,ck=load_model(y,s); E=Ed(y,ck); TR=Ed(y,ck,'train'); f=E.f; c={k:i for i,k in enumerate(E.cols)}; PE=E.sl['player_feature_columns'].stop; nm=E.cols[:PE]
        q=ck['scalers']['player_feature_columns']; sd={n:q.std[j] for j,n in enumerate(q.columns)}; o0=fwd(m,E,E.X)['mu_effective']
        def rec(name,kind,X,mask): d=(fwd(m,E,X)['mu_effective']-o0)[mask]; out.append(dict(year=y,seed=s,test=name,kind=kind,effect=d.mean(),share_expected=(d>0).mean(),n=int(mask.sum())))
        U=~pd.Series(TR.key).duplicated().to_numpy(); P=TR.X[U]; Pf=TR.f[U].reset_index(drop=True)
        for k,vol,pre in(('bat','bat_balls',BAT),('bowl','bowl_balls',BOWL)):
            msk=(f[vol].fillna(0)>=300).to_numpy()&(f[f'venue_{k}_is_missing'].fillna(1)==0).to_numpy()
            sf=f.loc[msk,f'venue_{k}_fit_home'].std(); si=(f.loc[msk,f'venue_{k}_impact_home']-f.loc[msk,f'venue_{k}_fit_home']).std()
            i,j=c[f'venue_{k}_impact_home'],c[f'venue_{k}_fit_home']
            X=E.X.copy(); X[:,i]+=np.float32(si/sd[f'venue_{k}_impact_home']); rec(f'CAPE {k} rating 1 SD better (everywhere)','venue',X,msk)
            X=E.X.copy(); X[:,i]+=np.float32(sf/sd[f'venue_{k}_impact_home']); X[:,j]+=np.float32(sf/sd[f'venue_{k}_fit_home']); rec(f'Suits the home grounds 1 SD better ({k})','venue',X,msk)
            kk=((Pf[vol].fillna(0)>=300)&(Pf[f'venue_{k}_is_missing'].fillna(1)==0)).to_numpy(); p=P[kk]; allc=[c[n] for n in nm if n.startswith(pre)]+[i]
            for lead,sg in ((('bat_strike_rate',1),('bat_average',1)) if k=='bat' else (('bowl_economy',-1),('bowl_wickets_per_24',1))):
                for kind,ctl in(('all, CAPE too',0),('same type and overs, CAPE too',1)):
                    Z=[np.ones(len(p)),p[:,c[vol]]]; cols=list(allc)
                    if ctl:
                        sh=[a for a in allc if 'share' in E.cols[a]]; cols=[a for a in allc if a not in sh]; Z+=[p[:,a] for a in sh]+[Pf.loc[kk,t].fillna(0).to_numpy(float) for t in (('pace','finger_spin','wrist_spin') if k=='bowl' else ('opener','finisher'))]
                    Z=np.column_stack(Z); r=p[:,c[lead]]-Z@np.linalg.lstsq(Z,p[:,c[lead]],rcond=None)[0]; sl=r@p[:,cols]/(r@r); X=E.X.copy(); X[:,cols]+=(sg*r.std()*sl).astype(np.float32); rec(lead,kind,X,msk)
                    if s==0: cor.append(dict(year=y,statistic=lead,held_equal=kind,r_with_cape_rating=np.corrcoef(r,p[:,i])[0,1],n=len(p)))
pd.DataFrame(cor).round(3).to_csv(OUT+'/tables/record_and_cape_correlation.csv',index=False); D=pd.DataFrame(out); D.to_csv(WORK+'/direction_b.csv',index=False); D['pct']=100*(np.exp(D.effect)-1); p=D.pivot_table(index=['test','kind'],columns=['year','seed'],values='pct',sort=False).round(1); 
for y in(2025,2026): p[f's{y}']=D[D.year==y].groupby(['test','kind']).share_expected.mean().round(2)
pd.set_option('display.width',200); print(p.to_string())
