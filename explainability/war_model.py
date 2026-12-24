"""usage: war7.py tables.parquet outdir"""
import os,sys; sys.path.insert(0,os.environ['XAI_REPO'])
import numpy as np,pandas as pd,warnings; warnings.filterwarnings('ignore'); from itertools import combinations; from math import factorial
import valuation_model.player_war as PW; from scipy.stats import rankdata
P,OUT=sys.argv[1:3]; t=pd.read_parquet(P); print(t.shape,t.columns.tolist()[:12],{k:t[k].unique().tolist()[:6] for k in('seed','report_year') if k in t}); 
if 'seed' in t: print('seeds',t.seed.astype(str).value_counts().to_dict())
W={}
if 'seed' in t:
    s=[x for x in t.seed.astype(str).unique() if x in('ensemble','mean')] or [t.seed.astype(str).unique()[0]]; print('using seed',s[0]); t=t[t.seed.astype(str)==s[0]]
for y,g in (t.groupby('report_year') if 'report_year' in t else [(y,t) for y in range(2022,2027)]):
    g=g[g.auction_year<=y].reset_index(drop=True); W[int(y)]=g
G={'market':PW.MARKET_FEATURES,'auction so far':PW.SO_FAR_FEATURES,'player':PW.PLAYER_FEATURES,'network':PW.NETWORK_FEATURES}; names=list(G); subs=[c for k in range(5) for c in combinations(names,k)]
if PW.SO_FAR_FEATURES[0] not in t: 
    for g in W.values(): g[PW.SO_FAR_FEATURES[0]]=PW.share_contested_so_far(g)
PR={};C={};coefs={};pair={}
for y,g in W.items():
    tr,te=g[g.auction_year<y],g[(g.auction_year==y)&(g.sold>0)]; c=te.contested.to_numpy()>.5; C[y]=(c,te.log_multiple.to_numpy())
    for s in subs:
        if s: m=PW.fit_player_war_model(tr,features=[f for x in s for f in G[x]]).predict(te); PR[y,s]=(np.clip(m.p_contested.to_numpy(),1e-3,1-1e-3),m['mult_mean'].to_numpy())
        else: PR[y,s]=(np.full(len(te),tr.loc[tr.sold>0,'contested'].mean()),np.full(len(te),tr.loc[tr.contested>0,'log_multiple'].mean()))
    m=PW.fit_player_war_model(tr); coefs[y]=m.coefficients()['contested_logit'].drop('intercept')
    n=list(m.features); mu,sd=m.chance_moments_; w=m.w_contest_[1:]; q=te[te.has_rich2>0].log_rich2.quantile([.1,.5,.9]).to_numpy(); a=w[n.index('has_rich2')]/sd[n.index('has_rich2')]; b=w[n.index('log_rich2')]/sd[n.index('log_rich2')]
    pair[y]=dict(share_with_second=te.has_rich2.mean(),none_to_p10=a+b*q[0],none_to_median=a+b*q[1],none_to_p90=a+b*q[2],p10_to_p90=b*(q[2]-q[0]))
def score(y,s,i,k):
    p,z=PR[y,s]; c,l=C[y]; p,z,c,l=p[i],z[i],c[i],l[i]
    if k=='log_loss': return -np.mean(np.log(np.where(c,p,1-p)))
    if k=='auc': r=rankdata(p); n1=c.sum(); return (r[c].sum()-n1*(n1+1)/2)/(n1*(~c).sum())
    return np.mean(np.abs(z[c]-l[c]))
def split(y,i,k):
    sg=1 if k=='auc' else -1; return splitv({s:sg*score(y,s,i,k) for s in subs})
def splitv(v):
    o={}
    for g in names:
        rest=[h for h in names if h!=g]; o[g]=sum(factorial(r)*factorial(3-r)/24*(v[tuple(h for h in names if h in sub or h==g)]-v[sub]) for r in range(4) for sub in combinations(rest,r))
    o['full']=v[tuple(names)]-v[()]; o['no player or network']=v[tuple(names)]-v[('market','auction so far')]; return o
full={y:np.arange(len(C[y][0])) for y in W}
def table(k,reps):
    d=pd.DataFrame({y:split(y,full[y],k) for y in W}); d['mean']=d.mean(axis=1); rng=np.random.default_rng(0)
    if k!='auc':
        L={}
        for y in W:
            for s in subs:
                p,z=PR[y,s]; c,l=C[y]; L[y,s]=-np.log(np.where(c,p,1-p)) if k=='log_loss' else np.where(c,np.abs(z-l),np.nan)
        I={y:[rng.integers(0,len(full[y]),len(full[y])) for _ in range(reps)] for y in W}; M={(y,s):np.array([np.nanmean(L[y,s][i]) for i in I[y]]) for y in W for s in subs}
        f=lambda y,r:splitv({s:-M[y,s][r] for s in subs}); B=pd.concat([pd.DataFrame({y:f(y,r) for y in W}).mean(axis=1) for r in range(reps)],axis=1)
    else: B=pd.concat([pd.DataFrame({y:split(y,rng.integers(0,len(full[y]),len(full[y])),k) for y in W}).mean(axis=1) for _ in range(reps)],axis=1)
    d['low'],d['high']=B.quantile(.025,axis=1),B.quantile(.975,axis=1); d.columns=[str(c) for c in d]; d.round(4).to_csv(f'{OUT}/war_explain_shapley_{k}.csv'); print(k); print(d.round(4).to_string())
    if k=='log_loss': sh=(B.loc[names]/B.loc[names].sum()); print('shares',(d['mean'][names]/d['mean'][names].sum()).round(3).to_dict(),'player+network share',round(d['mean'][['player','network']].sum()/d['mean'][names].sum(),3),sh.loc[['player','network']].sum().quantile([.025,.975]).round(3).tolist())
table('log_loss',500); table('auc',60); table('size_error',200)
al=pd.DataFrame([{'inputs':' + '.join(s) or 'none',**{k:np.mean([score(y,s,full[y],k) for y in W]) for k in('log_loss','auc','size_error')}} for s in subs]); al.round(4).to_csv(f'{OUT}/war_explain_subsets_mean.csv',index=False); print(al.round(4).to_string())
E_=pd.DataFrame(coefs); Y=list(E_); E_['mean']=E_.mean(axis=1); E_['same_sign']=(np.sign(E_[Y]).nunique(axis=1)==1); E_=E_.loc[E_['mean'].abs().sort_values(ascending=False).index]; E_.columns=[str(c) for c in E_]; E_.round(3).to_csv(f'{OUT}/war_explain_effects.csv'); print(E_.head(14).round(3).to_string()); q=pd.DataFrame(pair); q['mean']=q.mean(axis=1); q.round(3).to_csv(f'{OUT}/war_explain_second_team.csv'); print(q.round(3).to_string())
