"""do teams pay more for players whose record suits their own grounds? within-lot: buyer against the other teams"""
from lib import *; import warnings; warnings.filterwarnings('ignore')
import statsmodels.api as sm
d=edition_rows(); R=[]
for k,vol in(('bowl','bowl_balls'),('bat','bat_balls')):
    q=d[(d[vol].fillna(0)>=300)&(d[f'venue_{k}_is_missing']==0)].copy(); q=q[q.groupby('lot').won.transform('sum')==1]
    q['fit']=q[f'venue_{k}_fit_home']; q['sfit']=(q.fit-q.groupby('lot').fit.transform('mean')); q['sfit']/=q.sfit.std(); q['w']=q.won-q.groupby('lot').won.transform('mean'); q['b']=q.bid-q.groupby('lot').bid.transform('mean'); 
    C=['remaining_purse','remaining_slots','focus_team_needed_max','focus_team_bought_mean']; X=np.column_stack([q.sfit]+[(q[c]-q.groupby('lot')[c].transform('mean'))/q[c].std() for c in C]+[pd.get_dummies(q.team).astype(float).sub(0.1).to_numpy()[:,1:]])
    for t in('w','b'):
        r=sm.OLS(q[t],X).fit(cov_type='cluster',cov_kwds={'groups':pd.factorize(q.lot)[0]}); R.append(dict(role=k,lots=q.lot.nunique(),team_action={'w':'buys','b':'bids'}[t],effect_of_1sd_fit=np.asarray(r.params)[0],t=np.asarray(r.tvalues)[0],base_rate=(q.won if t=='w' else q.bid).mean()))
R=pd.DataFrame(R).round(4); R.to_csv(OUT+'/tables/ground_fit_and_real_bids.csv',index=False); print(R.to_string())
