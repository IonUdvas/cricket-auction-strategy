"""Does KKR bid less than its purse and open slots predict?  One row per lot and team; bid = the team entered the
bidding (or bought the player); compared within the lot, with remaining purse and open slots held fixed."""
from lib import *; import warnings; warnings.filterwarnings('ignore')
d=edition_rows()
C=['remaining_purse','remaining_slots']; dm=lambda q,v:v-pd.Series(v).groupby(q.lot.to_numpy()).transform('mean').to_numpy(); R=[]
for t in sorted(d.team.unique()):
    for y,q in d.groupby('auction_year'):
        if not (q.team==t).any(): continue
        X=np.column_stack([dm(q,q[c].astype(float).to_numpy()/q[c].std()) for c in C]+[dm(q,(q.team==t).astype(float).to_numpy())]); Y=dm(q,q.bid.to_numpy()); b=np.linalg.lstsq(X,Y,rcond=None)[0]; e=Y-X@b
        S=pd.DataFrame(X*e[:,None]).groupby(q.lot.to_numpy()).sum().to_numpy(); B=np.linalg.inv(X.T@X); se=np.sqrt((B@S.T@S@B)[-1,-1])
        R.append(dict(team=t,year=y,points=100*b[-1],low=100*(b[-1]-1.96*se),high=100*(b[-1]+1.96*se),bid_rate_pct=100*q[q.team==t].bid.mean(),average_rate_pct=100*q.bid.mean()))
R=pd.DataFrame(R); R.round(2).to_csv(OUT+'/tables/team_bid_habits.csv',index=False); print(R[R.team=='KKR'].round(1).to_string(index=False))
P=R[R.year<=2025].groupby('team').points.agg(['mean','std','size',lambda v:(v<0).sum()]); P['t']=P['mean']/(P['std']/P['size']**.5); print(P.round(2).to_string()); print('average rate 2018-25',round(100*d[d.auction_year<=2025].bid.mean(),1))
