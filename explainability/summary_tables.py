"""Tables that need no new network runs: all direction tests, team names, the economy check, and economy against real prices.
Run after directions.py and directions_record.py."""
from lib import *; import warnings; warnings.filterwarnings('ignore')
import statsmodels.api as sm
pct=lambda e:100*(np.exp(e)-1); T_=OUT+'/tables/'
a,b=pd.read_csv(WORK+'/direction.csv'),pd.read_csv(WORK+'/direction_b.csv')
def spread(d,by): return d.groupby(by,sort=False).effect.agg(pct=lambda v:pct(v.mean()),low=lambda v:pct(v.min()),high=lambda v:pct(v.max()),same_sign_all_seeds=lambda v:len(set(np.sign(v)))==1).reset_index()
A=pd.concat([a,b]); spread(A,['test','kind','year']).round(3).to_csv(T_+'directions_all.csv',index=False)
t=pd.read_csv(WORK+'/teams.csv'); N=spread(t,['team','year']); N.round(3).to_csv(T_+'team_names.csv',index=False); print(N.pivot(index='team',columns='year',values='pct').round(1).to_string())
for y,g in t.groupby('year'): print(y,'agreement of the ten name effects between seeds (r)',g.pivot(index='team',columns='seed',values='effect').corr().round(3).to_numpy()[np.triu_indices(3,1)].tolist())
# economy: which rows of the direction tests make the step-by-step check
E_=[('1 economy columns only',a,'Bowler: economy 1 SD better','only this statistic'),('2 rest of the record moves too, CAPE rating fixed',a,'Bowler: economy 1 SD better','record moves with it'),('3 as 2, among bowlers alike in type and overs',a,'Bowler: economy 1 SD better','same type and overs'),
    ('4 as 2, CAPE rating moves too',b,'bowl_economy','all, CAPE too'),('5 as 4, among bowlers alike in type and overs',b,'bowl_economy','same type and overs, CAPE too')]
R=[]
for lab,d,n,k in E_:
    q=d[(d.test==n)&(d.kind==k)]; assert len(q)==6,(lab,len(q))
    for y,g in q.groupby('year'): R.append(dict(row=lab,year=y,pct=pct(g.effect.mean()),low=pct(g.effect.min()),high=pct(g.effect.max()),share_up=g.share_expected.mean()))
pd.DataFrame(R).round(2).to_csv(T_+'economy.csv',index=False)
# economy, the CAPE rating and real prices: one row per sold bowler and auction, 300 career balls or more
O=[]
d=edition_rows().drop_duplicates(['auction_year','playerId']); d=d[(d.bowl_balls.fillna(0)>=300)&(d.venue_bowl_is_missing==0)]
p=pd.to_numeric(d.auctionPrice,errors='coerce'); d=d.assign(lp=np.log(p.where(p>0)*T.price_scale(d))).dropna(subset=['lp']); z=lambda s:(s-s.mean())/s.std()
X=sm.add_constant(pd.concat([z(d.bowl_economy.astype(float)).rename('worse economy'),z(d.venue_bowl_impact_home.astype(float)).rename('better CAPE rating'),pd.get_dummies(d.auction_year,prefix='y',drop_first=True,dtype=float)],axis=1))
r=sm.OLS(d.lp,X).fit(cov_type='cluster',cov_kwds={'groups':pd.factorize(d.playerId)[0]}); O+=[dict(what=f'log price per 1 SD, the other held fixed: {c}',value=r.params[c],t=r.tvalues[c],n=len(d)) for c in('worse economy','better CAPE rating')]
O=pd.DataFrame(O).round(3); O.to_csv(T_+'economy_and_real_prices.csv',index=False); print(O.to_string())
