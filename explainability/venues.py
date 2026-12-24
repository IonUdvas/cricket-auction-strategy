"""Home grounds: what they are like, what the network does with them, and whether they matter.

1. What each home ground is like, against the same competition and season, and which grounds are alike.
2. Whether a ground stays like itself: the same ground three years on against every other ground.
3. How much a player's ground fit differs between the ten teams, next to his rating.
4. Whether the rating and the fit, both computed before the auction, show up in the IPL season that followed.
5. What the network does with a team's grounds: every team moved to another team's ground, nothing else changed.
6. Which players on the list suit each team's grounds best.
(How suiting the grounds moves a value, whether real teams pay for it, and what refitting without it costs come from directions_record.py,
ground_fit_and_real_bids.py and refit_table.py.)

Needs XAI_FEED (the venue-impact feed folder) and XAI_BBB (matches.parquet, deliveries.parquet)."""
from lib import *; import json,warnings; warnings.filterwarnings('ignore')
import statsmodels.api as sm
from input_creation_2 import venue_impact as VI
FEED,BBB=os.environ['XAI_FEED'],os.environ['XAI_BBB']; T_=OUT+'/tables/'; pct=lambda e:100*(np.exp(e)-1)
impact,lines,manifest=VI.load_feed(FEED); HOMES=VI.load_home_grounds(); short=lambda v:v.replace(' Cricket Stadium','').replace(' International','').replace(' Stadium','').replace('Bharat Ratna Shri Atal Bihari Vajpayee ','').replace('Dr. Y.S. Rajasekhara Reddy ','').replace('Maharaja Yadavindra Singh','Yadavindra Singh').replace('Himachal Pradesh Cricket Association','HPCA')
rows=pd.read_parquet(FEED+'/venue_rows.parquet'); rows[['venue','band']]=rows.row.str.extract(r'^(.*) \[(.*)\]$')
teams=sorted(HOMES); weights=lambda y:{t:VI.home_weights(HOMES,t,y,sorted(impact[impact.auction_year==y].venue.unique())) for t in teams}
# ---- 1 the grounds as they stood before the last auction
Y=int(rows.auction_year.max()); now=rows[rows.auction_year==Y]; W=weights(Y); homes=sorted({v for w in W.values() for v in w}); last=now.sort_values('band').groupby('venue').last(); last=last.loc[[v for v in homes if v in last.index]]
F=['runs_per_ball','boundary_pct','six_pct','dot_pct','wkt_per_ball','first_innings_runs','dot_pp','runs_death','six_death','wkt_death']; spin='spin_minus_pace_runs_mid'
G=pd.DataFrame({'teams':[', '.join(t for t in teams if v in W[t]) for v in last.index],'seasons':last.band,'first_innings_runs':last.first_innings_runs,'runs_per_over_at_death':6*last.runs_death,'sixes_pct':100*last.six_pct,'dot_balls_pct':100*last.dot_pct,'spin_minus_pace_runs_per_over_middle':6*last[spin]}).sort_values('first_innings_runs',ascending=False)
G.index=[short(v) for v in G.index]; G.round(2).to_csv(T_+'venue_grounds.csv'); print(f'1. Home grounds before the {Y} auction, against the same competition and season (0 = an average ground)'); print(G.round(1).to_string())
Z=(now[F]-now[F].mean())/now[F].std(); Z.index=now.row; z=Z.reindex(last.row).fillna(0); z.index=[short(v) for v in last.index]; D=pd.DataFrame(np.sqrt(((z.to_numpy()[:,None]-z.to_numpy()[None])**2).mean(2)),z.index,z.index); D.round(3).to_csv(T_+'venue_distance.csv')
near=pd.DataFrame({'most_like':[D.loc[v].drop(v).idxmin() for v in D],'distance':[D.loc[v].drop(v).min() for v in D],'least_like':[D.loc[v].idxmax() for v in D]},D.index); print('\nWhich home grounds play alike (distance in standard deviations over all grounds)'); print(near.round(2).to_string())
# ---- 2 does a ground stay like itself?
X=Z.dropna(); v=X.index.str.extract(r'^(.*) \[(\d+)-(\d+)\]$'); ven,start=v[0].to_numpy(),v[1].astype(int).to_numpy(); A=X.to_numpy(); same,other,rank=[],[],[]
for i in range(len(A)):
    j=np.flatnonzero((ven==ven[i])&(start==start[i]+3)); k=np.flatnonzero((ven!=ven[i])&(start==start[i]+3))
    if len(j) and len(k)>=10: d=np.sqrt(((A[k]-A[i])**2).mean(1)); s=np.sqrt(((A[j[0]]-A[i])**2).mean()); same.append(s); other.append(np.median(d)); rank.append((d<s).mean())
S=pd.DataFrame([dict(grounds=len(same),same_ground_three_years_on=np.mean(same),typical_other_ground=np.mean(other),share_of_other_grounds_closer=np.mean(rank))]); S.round(3).to_csv(T_+'venue_stability.csv',index=False); print('\n2. Does a ground stay like itself? (0.5 of other grounds closer would mean its past says nothing)'); print(S.round(3).to_string(index=False))
# ---- 3 rating against fit
d=edition_rows(2026); O=[]
for k in('bat','bowl'):
    q=d[d[f'venue_{k}_is_missing']==0]; fit=q[f'venue_{k}_fit_home']; rating=q[f'venue_{k}_impact_home']-fit; O.append(dict(role={'bat':'batting','bowl':'bowling'}[k],sd_of_rating_between_players=rating.groupby(q.lot).first().std(),sd_of_fit_between_teams=np.sqrt(fit.groupby(q.lot).var().mean())))
O=pd.DataFrame(O); O['fit_as_share_of_rating']=O.iloc[:,2]/O.iloc[:,1]; O.round(5).to_csv(T_+'venue_rating_and_fit.csv',index=False); print('\n3. How much does the ground change a player? (impact per ball)'); print(O.round(4).to_string(index=False))
# ---- 4 did it show up in the next season?
dl=pd.read_parquet(BBB+'/deliveries.parquet',columns=['match_id','match_date','competition','venue','innings','is_super_over','striker_id','bowler_id','runs_batter','is_wide','is_wicket']); cl=VI.cricsheet_match_lines(dl); names=VI.bridge(lines,cl).dropna(subset=['cape_name']).set_index('person_id').cape_name
alias=manifest.get('venue_aliases',{}); known=set(impact.venue); city=pd.read_parquet(BBB+'/matches.parquet').set_index('match_id').city
g=dl[dl.competition.astype(str).str.contains('Indian Premier|IPL',regex=True)&dl.innings.isin([1,2])&~dl.is_super_over.fillna(False).astype(bool)&~dl.is_wide.fillna(False).astype(bool)].copy()
def place(v,c):
    for n in(v,f'{v}, {c}'):
        n=alias.get(n,n)
        if n in known: return n
    q=[k for k in known if k.startswith(str(v).split(',')[0]+',') or k==str(v).split(',')[0]]; return q[0] if len(q)==1 else None
u=g.groupby('match_id').venue.first(); u=pd.Series({m:place(x,city.get(m)) for m,x in u.items()}); g['ground']=g.match_id.map(u); g['runs']=pd.to_numeric(g.runs_batter,errors='coerce').fillna(0); m=g.groupby('match_id').agg(rs=('runs','sum'),n=('runs','size')); g['rs'],g['n']=g.match_id.map(m.rs),g.match_id.map(m.n)
cut=impact.groupby('auction_year').cutoff.first().map(pd.Timestamp); g['year']=0
for y,c in cut.items(): g.loc[(g.match_date>c)&(g.match_date<c+pd.Timedelta(days=330)),'year']=y
g=g[(g.year>0)&g.ground.notna()]; print(f'\n4. IPL balls after each auction matched to a ground in the feed: {len(g):,} of the seasons {int(g.year.min())} to {int(g.year.max())}'); R=[]
for k,who,sg in(('bat','striker_id',1),('bowl','bowler_id',-1)):
    a=g.groupby(['year',who,'ground','match_id']).agg(r=('runs','sum'),b=('runs','size'),rs=('rs','first'),n=('n','first')).reset_index(); a['player']=a[who].map(names); a=a.dropna(subset=['player']); a['y']=sg*(a.r/a.b-(a.rs-a.r)/(a.n-a.b).clip(lower=1))       # against the rest of the same match, so the ground itself cancels
    a=a.merge(impact[impact.role==k][['auction_year','player','venue','rating','fit']],left_on=['year','player','ground'],right_on=['auction_year','player','venue']); c=sm.add_constant(a[['rating','fit']]/a[['rating','fit']].std()); r=sm.WLS(a.y,c,weights=a.b).fit(cov_type='cluster',cov_kwds={'groups':pd.factorize(a.player)[0]})
    for n in('rating','fit'): R.append(dict(role={'bat':'batting','bowl':'bowling'}[k],predictor={'rating':'rating (how good he is)','fit':'fit (how much the ground suits him)'}[n],runs_per_100_balls_for_1sd=100*r.params[n],low=100*r.conf_int().loc[n,0],high=100*r.conf_int().loc[n,1],t=r.tvalues[n],player_matches=len(a),players=a.player.nunique()))
R=pd.DataFrame(R).round(2); R.to_csv(T_+'venue_next_season.csv',index=False); print('Do the rating and the fit from before the auction show up in the season after it? (runs saved or scored against the rest of the match)'); print(R.to_string(index=False))
# ---- 5 the same teams on other grounds
M=[]; H={}; L={}
for y in(2025,2026):
    va=pickle.load(open(CACHE[y],'rb'))[1]; hv=VI.HomeVenueFeatures.for_frame(va,FEED); wy=weights(y); at={t:max(w,key=w.get) for t,w in wy.items() if w}; cols=VI.feature_columns()
    for s in range(3):
        mod,ck=load_model(y,s); E=Ed(y,ck); o0=fwd(mod,E,E.X)['mu_effective']; q=ck['scalers']['player_feature_columns']; pos={c:i for i,c in enumerate(q.columns)}; H.setdefault(y,[]).append(o0); L[y]=E.f
        for v in sorted(set(at.values())):
            if (y,v) not in H: H[y,v]=hv.features(E.f,{t:{v.lower():1} for t in teams if t in set(E.f.team)})
            X=E.X.copy(); z=q.transform(E.f.assign(**{c:H[y,v][c].to_numpy() for c in cols}))
            for c in cols: X[:,pos[c]]=z[:,pos[c]]
            e=fwd(mod,E,X)['mu_effective']-o0; away=np.array([at[t]!=v for t in E.f.team]); e=e[away]; M.append(dict(year=y,seed=s,everyone_plays_at=short(v),mean_change_pct=pct(e.mean()),typical_change_pct=pct(np.abs(e).mean()),largest_pct=pct(np.quantile(np.abs(e),.99))))
M=pd.DataFrame(M); M=M.groupby(['year','everyone_plays_at']).agg(mean_change_pct=('mean_change_pct','mean'),lowest_seed=('mean_change_pct','min'),highest_seed=('mean_change_pct','max'),typical_change_pct=('typical_change_pct','mean'),largest_pct=('largest_pct','mean')).reset_index(); M.round(2).to_csv(T_+'venue_moves.csv',index=False); print('\n5. What the network changes when every team is moved to one ground (values, %)'); print(M.round(2).to_string(index=False))
# ---- 6 who suits whom
B=[]; BASE=[]
for y in(2025,2026):
    f=L[y].assign(value=np.exp(np.mean(H[y],0))/T.price_scale(L[y])); f=f[able(f,f.upper,f.basePrice)]
    for k,vol in(('bat','bat_balls'),('bowl','bowl_balls')):
        q=f[(f[f'venue_{k}_is_missing']==0)&(f[vol].fillna(0)>=300)]
        BASE.append((q.playsForTeam==q.team).to_numpy())
        for t,h in q.groupby('team'):
            for r in h.nlargest(5,f'venue_{k}_fit_home').itertuples(): B.append(dict(year=y,team=t,role={'bat':'batting','bowl':'bowling'}[k],player=r.playerName,fit_per_100_balls=100*getattr(r,f'venue_{k}_fit_home'),rating_and_fit_per_100_balls=100*getattr(r,f'venue_{k}_impact_home'),network_value_lakh=r.value,sold_to=r.playsForTeam if pd.notna(r.playsForTeam) else 'unsold',price_lakh=r.auctionPrice))
B=pd.DataFrame(B).round(2); B.to_csv(T_+'venue_best_suited.csv',index=False); b=B[B.year==2026]; print('\n6. The player on the 2026 list whose record suits each team\'s grounds best'); print(b.groupby(['team','role']).head(1).drop(columns='year').to_string(index=False)); hit=(B.sold_to==B.team).mean(); print(f'Teams bought {hit:.1%} of the five players who suited their grounds best (both auctions); they bought {np.concatenate(BASE).mean():.1%} of all the players they could bid on.')
