from lib import *; import warnings; warnings.filterwarnings('ignore')
out=[];curves=[];teams=[]
BAT,BOWL=('bat_','recent_bat','ipl_bat'),('bowl_','recent_bowl','ipl_bowl')
for y in(2025,2026):
    for s in range(3):
        m,ck=load_model(y,s); E=Ed(y,ck); TR=Ed(y,ck,'train'); f=E.f; c={k:i for i,k in enumerate(E.cols)}; PE=E.sl['player_feature_columns'].stop
        SC={n:(q.log_mask[j],q.mean[j],q.std[j]) for b in BL if b!='role_columns' for q in [ck['scalers'][b]] for j,n in enumerate(q.columns)}
        def z(n,v):
            if n not in SC: return v
            l,mu,sd=SC[n]; v=np.asarray(v,float); return np.clip(((np.log1p(np.maximum(v,0)) if l else v)-mu)/sd,-10,10)
        o0=fwd(m,E,E.X)
        def rec(name,d,exp,kind,mask=None):
            d=d if mask is None else d[mask]; out.append(dict(year=y,seed=s,test=name,kind=kind,expected=exp,effect=d.mean(),share_expected=(d*exp>0).mean(),n=len(d)))
        def eff(name,setv,exp,kind='set',mask=None):
            Xa=E.X.copy();Xb=E.X.copy()
            for n,(a,b) in setv.items(): Xa[:,c[n]]=z(n,a); Xb[:,c[n]]=z(n,b)
            rec(name,fwd(m,E,Xb)['mu_effective']-fwd(m,E,Xa)['mu_effective'],exp,kind,mask)
        bat=f.bat_balls.fillna(0).to_numpy()>=300; bow=f.bowl_balls.fillna(0).to_numpy()>=300
        eff('Base price: 50 to 200 lakh',{'ctx_basePrice':(50,200)},1)
        eff('Last salary: 50 to 1,000 lakh',{'last_salary':(50,1000),'last_salary_is_missing':(0,0)},1)
        eff('Uncapped to capped',{'capped':(0,1),'capped_is_missing':(0,0)},1)
        eff('Age: 23 to 33',{'age':(23,33),'age_is_missing':(0,0)},-1)
        eff('Indian to overseas',{'ctx_isPlayerOverseas':(0,1)},1)
        eff('Team purse: 1,000 to 6,000 lakh',{'remaining_purse':(1000,6000)},1)
        eff('IPL balls last season: 0 to 300',{'ipl_last_season_balls':(0,300)},1)
        R12=[x[:-7] for x in E.cols if x.endswith('_needed') and not x.startswith('focus') and x!='untagged_needed']
        for lab,suf,lo,hi,foc,ex in(('Team short of his role: 0 to 2 players','_needed',0,2,'focus_team_needed_',1),('Team already has his role: 0 to 3 players','_bought',0,3,'focus_team_bought_',-1)):
            Xa=E.X.copy();Xb=E.X.copy();has=np.zeros(len(f),bool)
            for r in R12:
                if r not in f: continue
                k=f[r].fillna(0).to_numpy(float)>.5; has|=k; n=r+suf; Xa[k,c[n]]=z(n,lo);Xb[k,c[n]]=z(n,hi)
            for q in('min','max','mean'): n=foc+q; Xa[has,c[n]]=z(n,lo);Xb[has,c[n]]=z(n,hi)
            if suf=='_needed': n='focus_team_wants_any'; Xa[has,c[n]]=z(n,0);Xb[has,c[n]]=z(n,1)
            rec(lab,fwd(m,E,Xb)['mu_effective']-fwd(m,E,Xa)['mu_effective'],ex,'set',has)
        eff('Scarcity of his role: 10th to 90th percentile',{n:tuple(np.nanpercentile(TR.f[n].astype(float),[10,90])) for n in('focus_scarcity_max','focus_scarcity_mean')},1)
        for k,mask in(('bat',bat),('bowl',bow)):
            w=(f[f'venue_{k}_is_missing'].fillna(1)==0).to_numpy()&mask
            for part,cols in(('overall at the home grounds',[f'venue_{k}_impact_home']),('extra at such grounds',[f'venue_{k}_fit_home']),('both',[f'venue_{k}_impact_home',f'venue_{k}_fit_home'])):
                eff(f'Venue {k}: {part}, -1 to +1 SD',{n:tuple(f[n][w].mean()+q*f[n][w].std() for q in(-1,1)) for n in cols},1,'venue',w)
        # skills
        U=~pd.Series(TR.key).duplicated().to_numpy(); P=TR.X[U]; Pf=TR.f[U].reset_index(drop=True); nm=E.cols[:PE]
        rl=lambda F,ks:np.column_stack([F[k].fillna(0).to_numpy(float) for k in ks])
        own=lambda pre,w,i:[c[n] for n in nm if n.startswith(pre) and w(n)]
        for lab,lead,sign,pre,vol,mask in(('Batter: strike rate','bat_strike_rate',1,BAT,'bat_balls',bat),('Batter: average','bat_average',1,BAT,'bat_balls',bat),('Bowler: economy','bowl_economy',-1,BOWL,'bowl_balls',bow),('Bowler: wickets per 24 balls','bowl_wickets_per_24',1,BOWL,'bowl_balls',bow)):
            k=Pf[vol].fillna(0).to_numpy()>=300; p=P[k]; allc=[c[n] for n in nm if n.startswith(pre)]
            for kind,ctl in(('record moves with it',[]),('same type and overs',['share'])):
                Z=[np.ones(k.sum()),p[:,c[vol]]]; cols=allc
                if ctl:
                    sh=[i for i in allc if 'share' in E.cols[i]]; Z+=[p[:,i] for i in sh]; cols=[i for i in allc if i not in sh]
                    Z+=[Pf.loc[k,t].fillna(0).to_numpy(float) for t in (('pace','finger_spin','wrist_spin') if vol=='bowl_balls' else ('opener','finisher'))]
                Z=np.column_stack(Z); r=p[:,c[lead]]-Z@np.linalg.lstsq(Z,p[:,c[lead]],rcond=None)[0]; sl=r@p[:,cols]/(r@r)
                X=E.X.copy(); X[:,cols]+=(sign*r.std()*sl).astype(np.float32); rec(lab+' 1 SD better',fwd(m,E,X)['mu_effective']-o0['mu_effective'],1,kind,mask)
            word={'bat_strike_rate':'strike_rate','bat_average':'average','bowl_economy':'economy','bowl_wickets_per_24':'wickets_per_24'}[lead]
            cs=[i for i in allc if word in E.cols[i]]; X=E.X.copy(); X[:,cs]+=(sign*p[:,cs].std(0)).astype(np.float32); rec(lab+' 1 SD better',fwd(m,E,X)['mu_effective']-o0['mu_effective'],1,'only this statistic',mask)
        for lab,pre,ups,dns,mask,vol in(('Batter: whole record 1 SD better',BAT,('strike_rate','average','boundary'),(),bat,'bat_balls'),('Bowler: whole record 1 SD better',BOWL,('wickets_per','dot_ball'),('economy',),bow,'bowl_balls')):
            k=Pf[vol].fillna(0).to_numpy()>=300; X=E.X.copy()
            for i in [c[n] for n in nm if n.startswith(pre)]:
                q=E.cols[i]; sg=1 if any(w in q for w in ups) else -1 if any(w in q for w in dns) else 0
                if sg: X[:,i]+=np.float32(sg*P[k][:,i].std())
            rec(lab,fwd(m,E,X)['mu_effective']-o0['mu_effective'],1,'whole',mask)
        for lab,vol,pre,mask in(('Batting balls x2, same rates','bat_balls',BAT,bat),('Bowling balls x2, same rates','bowl_balls',BOWL,bow)):
            X=E.X.copy()
            for n in [n for n in nm if n.startswith(pre) and n.endswith('_balls')]+['exp_matches','ipl_matches']: X[:,c[n]]=z(n,2*f[n].fillna(0).to_numpy(float))
            rec(lab,fwd(m,E,X)['mu_effective']-o0['mu_effective'],1,'set',mask)
        for n,g in(('ctx_basePrice',[20,30,50,75,100,150,200]),('age',range(18,41,2)),('last_salary',[20,50,100,200,500,1000,2000]),('remaining_purse',[100,300,600,1000,2000,4000,8000,12000]),('ipl_last_season_balls',[0,30,100,200,300,400])):
            for v in g: X=E.X.copy(); X[:,c[n]]=z(n,v); curves.append(dict(year=y,seed=s,feature=n,x=v,y=fwd(m,E,X)['mu_effective'].mean()))
        te=pickle.load(open(CACHE[y],'rb'))[2].get_encoder('team'); tt=sorted(f.team.unique()); v=pd.Series({t:fwd(m,E,E.X,np.full(len(f),int(te.transform(pd.Series([t])).iloc[0])))['mu_effective'].mean() for t in tt}); v=v-v.mean(); teams+=[dict(year=y,seed=s,team=t,effect=x) for t,x in v.items()]
D=pd.DataFrame(out); D.to_csv(WORK+'/direction.csv',index=False); pd.DataFrame(curves).to_csv(WORK+'/curves.csv',index=False); pd.DataFrame(teams).to_csv(WORK+'/teams.csv',index=False)
pd.set_option('display.width',220); D['pct']=100*(np.exp(D.effect)-1)
p=D.pivot_table(index=['test','kind'],columns=['year','seed'],values='pct',sort=False).round(1); p['share25']=D[D.year==2025].groupby(['test','kind']).share_expected.mean().round(2); p['share26']=D[D.year==2026].groupby(['test','kind']).share_expected.mean().round(2); print(p.to_string())
C=pd.read_csv(WORK+'/curves.csv'); print(C.pivot_table(index=['feature','x'],columns='year',values='y').round(2).to_string())
T_=pd.DataFrame(teams); T_['pct']=100*(np.exp(T_.effect)-1); print(T_.pivot_table(index='team',columns='year',values='pct').round(1).to_string())
