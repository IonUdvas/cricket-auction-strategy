"""Which teams does the network treat as alike, and does that hold?

A team's embedding vector means nothing by itself: its axes are arbitrary and only what the rest of the network does with it counts. So every
row of the held-out auction is valued ten times, once under each team's name with everything else (purse, squad, needs, player) unchanged. Two
teams are alike when those values are close. The raw embeddings' cosine is written too, for comparison.

Every network starts all ten embeddings at zero and shrinks them, so networks that differ only in the random start see the same bids and can
agree on a pattern that is chance in those bids. The stronger check is networks trained without one of the past auctions. The last check is
outside the network: do teams it calls alike go for the same players at an auction it never saw?

Reads checkpoints/ as lib.py does and, when XAI_HELD is set, XAI_HELD/H{year}_without{auction}_seed{s}.pt.
Writes tables/team_distance_{year}.csv, team_pairs.csv, team_neighbours.csv, team_name_effects.csv, team_similarity_agreement.csv, team_taste.csv,
team_similarity_and_real_bids.csv, team_name_and_real_bids.csv and figs/fig_team_similarity."""
from lib import *; import warnings; warnings.filterwarnings('ignore')
from itertools import combinations
from scipy.stats import spearmanr
from scipy.cluster.hierarchy import linkage,leaves_list
HELD=os.environ.get('XAI_HELD',''); T_=OUT+'/tables/'; pct=lambda e:100*(np.exp(e)-1)
def nets(y):
    """(name, kind, checkpoint) of every network for this auction"""
    for s in range(3): yield f'seed {s}','seed',load_model(y,s)
    for p in sorted(glob.glob(f'{HELD}/H{y}_without*_seed*.pt')) if HELD else []:
        ck=torch.load(p,weights_only=False); m=ValuationModel.from_config(ck['config'],ck['dims']); m.load_state_dict(ck['state_dict']); e,s=os.path.basename(p)[:-3].split('_without')[1].split('_seed')
        yield f'without {e}, seed {s}','held',(m.eval(),ck)
def kinds(f):
    g=lambda c:f[c].fillna(0).to_numpy(float) if c in f else np.zeros(len(f)); role=f.role.astype(str).str.upper()
    return {'overseas':g('ctx_isPlayerOverseas')>.5,'uncapped':g('capped')<.5,'aged 32 or more':g('age')>=32,'batters':role.eq('BATTER').to_numpy(),'keepers':role.eq('WICKETKEEPER').to_numpy(),'all-rounders':role.eq('ALL-ROUNDER').to_numpy(),
            'pace bowlers':role.eq('BOWLER').to_numpy()&(g('pace')>.5),'spin bowlers':role.eq('BOWLER').to_numpy()&((g('finger_spin')>.5)|(g('wrist_spin')>.5)),'base price 1.5 crore or more':g('basePrice')>=150}
V={}; NAMES=[]; TASTE=[]
for y in(2025,2026):
    enc=pickle.load(open(CACHE[y],'rb'))[2].get_encoder('team')
    for name,kind,(m,ck) in nets(y):
        E=Ed(y,ck); teams=sorted(E.f.team.unique()); idx=enc.transform(pd.Series(teams)).to_numpy()
        P=np.column_stack([fwd(m,E,E.X,np.full(len(E.f),i))['mu_effective'] for i in idx]); P-=P.mean(1,keepdims=True)
        e=m.intrinsic.team_embedding.weight.detach().numpy()[idx]; e=e-e.mean(0); n=np.linalg.norm(e,axis=1); cos=(e@e.T)/np.maximum(np.outer(n,n),1e-12)
        D=np.sqrt(((P[:,:,None]-P[:,None,:])**2).mean(0)); V[y,name]=dict(kind=kind,teams=teams,D=D,mean=P.mean(0),cos=cos)
        NAMES+=[dict(year=y,network=name,kind=kind,team=t,effect=v) for t,v in zip(teams,P.mean(0))]
        # taste: how a team's name moves a kind of player beyond what it does to everybody
        Q=P-P.mean(0)
        for k,w in kinds(E.f).items():
            if w.sum()>=30: TASTE+=[dict(year=y,network=name,team=t,players=k,effect=v) for t,v in zip(teams,Q[w].mean(0))]
up=np.triu_indices(10,1); PAIRS=[]; NEAR=[]; AG=[]; FIG={}
for y in(2025,2026):
    N={k[1]:v for k,v in V.items() if k[0]==y}; teams=next(iter(N.values()))['teams']; seeds=[k for k,v in N.items() if v['kind']=='seed']
    D=np.mean([N[k]['D'] for k in seeds],0); FIG[y]=(teams,D); pd.DataFrame(pct(D),teams,teams).round(2).to_csv(T_+f'team_distance_{y}.csv')
    A=np.stack([v['D'][up] for v in N.values()]); R=pd.DataFrame(A).rank(axis=1).to_numpy()
    for j,(a,b) in enumerate(zip(*up)): PAIRS.append(dict(year=y,team_a=teams[a],team_b=teams[b],distance_pct=pct(D[a,b]),low=pct(A[:,j].min()),high=pct(A[:,j].max()),rank_of_45=R[:len(seeds),j].mean(),rank_low=R[:,j].min(),rank_high=R[:,j].max(),embedding_cosine=np.mean([N[k]['cos'][a,b] for k in seeds]),networks=len(N)))
    for a,t in enumerate(teams):
        near=[teams[np.argsort(np.where(np.arange(10)==a,np.inf,v['D'][a]))[0]] for v in N.values()]; top=pd.Series(near).value_counts(); NEAR.append(dict(year=y,team=t,nearest=top.index[0],share_of_networks=top.iloc[0]/len(near),networks=len(near)))
    held=[k for k,v in N.items() if v['kind']=='held']
    for lab,pairs in(('two random starts',list(combinations(seeds,2))),('all auctions against one left out',[(f"seed {h.split('seed ')[1]}",h) for h in held])):
        if pairs: AG.append(dict(year=y,compared=lab,pairs=len(pairs),name_effect_r=np.mean([np.corrcoef(N[a]['mean'],N[b]['mean'])[0,1] for a,b in pairs]),lowest_name_effect_r=min(np.corrcoef(N[a]['mean'],N[b]['mean'])[0,1] for a,b in pairs),distance_rank_r=np.mean([spearmanr(N[a]['D'][up],N[b]['D'][up])[0] for a,b in pairs]),lowest_distance_rank_r=min(spearmanr(N[a]['D'][up],N[b]['D'][up])[0] for a,b in pairs),cosine_rank_r=np.mean([spearmanr(N[a]['cos'][up],N[b]['cos'][up])[0] for a,b in pairs])))
a,b=[np.mean([V[y,f'seed {s}']['D'][up] for s in range(3)],0) for y in(2025,2026)]; ma,mb=[np.mean([V[y,f'seed {s}']['mean'] for s in range(3)],0) for y in(2025,2026)]
AG.append(dict(year='2025 and 2026',compared='networks for the two auctions',pairs=1,name_effect_r=np.corrcoef(ma,mb)[0,1],distance_rank_r=spearmanr(a,b)[0]))
AG=pd.DataFrame(AG).round(3); AG.to_csv(T_+'team_similarity_agreement.csv',index=False); print('Do the networks agree on which teams are alike? (1 = fully)'); print(AG.to_string(index=False))
PAIRS=pd.DataFrame(PAIRS).round(3); PAIRS.to_csv(T_+'team_pairs.csv',index=False)
for y,g in PAIRS.groupby('year'): print(f'\n{y}: closest and furthest pairs, typical gap between the two values for the same player (%)'); q=g.sort_values('distance_pct'); print(pd.concat([q.head(5),q.tail(5)]).drop(columns='year').to_string(index=False))
NEAR=pd.DataFrame(NEAR).round(2); NEAR.to_csv(T_+'team_neighbours.csv',index=False); print('\nEach team\'s nearest team, and the share of networks that agree'); print(NEAR.pivot(index='team',columns='year',values=['nearest','share_of_networks']).to_string())
N_=pd.DataFrame(NAMES); S=N_.groupby(['year','team']).effect.agg(pct=lambda v:pct(v.iloc[:3].mean()),low=lambda v:pct(v.min()),high=lambda v:pct(v.max()),same_sign_all_networks=lambda v:len(set(np.sign(v)))==1).reset_index(); S.round(2).to_csv(T_+'team_name_effects.csv',index=False); print('\nWhat each name does to a value against the average team (%), range over all networks'); print(S.round(1).to_string(index=False))
Q=pd.DataFrame(TASTE).groupby(['year','team','players']).effect.agg(pct=lambda v:pct(v.iloc[:3].mean()),low=lambda v:pct(v.min()),high=lambda v:pct(v.max()),same_sign_all_networks=lambda v:len(set(np.sign(v)))==1).reset_index(); Q.round(2).to_csv(T_+'team_taste.csv',index=False)
k=Q[Q.same_sign_all_networks].copy(); k['size']=k.pct.abs(); print('\nLargest tastes that keep one sign in every network (% beyond the name\'s general effect)'); print(k.sort_values('size',ascending=False).drop(columns=['size','same_sign_all_networks']).head(12).round(2).to_string(index=False))
# outside the network: residual bids (purse and open slots held equal, lot removed), correlated between teams over the lots
d=edition_rows(2026); O=[]; LV=[]; rng=np.random.default_rng(0); C=['remaining_purse','remaining_slots']
for lab,q,y in(('2025 auction, not seen by the 2025 networks',d[d.auction_year==2025],2025),('2026 auction, not seen by the 2026 networks',d[d.auction_year==2026],2026),('2018 to 2024, seen in training',d[d.auction_year<2025],2025)):
    dm=lambda v:v-v.groupby(q.lot).transform('mean'); X=np.column_stack([dm(q[c].astype(float)/q[c].std()) for c in C]); Y=dm(q.bid).to_numpy(); W=pd.Series(Y-X@np.linalg.lstsq(X,Y,rcond=None)[0],q.index)
    teams,D=FIG[y]; M=W.groupby([q.lot,q.team]).first().unstack().reindex(columns=teams); M=M[M.abs().sum(axis=1)>1e-9]; K=M.corr(min_periods=20).to_numpy(); ok=np.isfinite(K[up]); r=spearmanr(-D[up][ok],K[up][ok])[0]
    name=pd.Series(np.mean([V[y,f'seed {s}']['mean'] for s in range(3)],0),teams); own=W.groupby(q.team).mean().reindex(teams); LV.append(dict(bids=lab,teams=len(teams),r=np.corrcoef(name,own)[0,1],r_without_KKR=np.corrcoef(name.drop('KKR'),own.drop('KKR'))[0,1]))
    B=[]
    for _ in range(2000): p=rng.permutation(10); B.append(spearmanr(-D[np.ix_(p,p)][up][ok],K[up][ok])[0])
    O.append(dict(bids=lab,lots=len(M),pairs=int(ok.sum()),rank_r=r,p_value=(np.sum(np.array(B)>=r)+1)/2001))
O=pd.DataFrame(O).round(3); O.to_csv(T_+'team_similarity_and_real_bids.csv',index=False); print('\nDo teams the network calls alike go for the same players? (rank correlation over the 45 pairs; p from shuffling the names)'); print(O.to_string(index=False))
LV=pd.DataFrame(LV).round(3); LV.to_csv(T_+'team_name_and_real_bids.csv',index=False); print('\nDo teams whose name lowers a value bid less often than their purse and open slots predict? (correlation over the ten teams)'); print(LV.to_string(index=False))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt; from matplotlib.colors import LinearSegmentedColormap; from figures import BLUE,INK,INK2,C as COL,L as LAB,save
cm=LinearSegmentedColormap.from_list('b',['#f4f7fd',BLUE]); f,ax=plt.subplots(1,2,figsize=(7.2,3.6),gridspec_kw={'wspace':.22}); top=max(pct(FIG[y][1]).max() for y in FIG)
for x,y in zip(ax,(2025,2026)):
    t,D=FIG[y]; o=leaves_list(linkage(D[up],'average',optimal_ordering=True)); Z=pct(D[np.ix_(o,o)]); im=x.imshow(np.where(np.eye(10)>0,np.nan,Z),cmap=cm,vmin=0,vmax=top); x.set_xticks(range(10),[t[i] for i in o],fontsize=6.8,rotation=90); x.set_yticks(range(10),[t[i] for i in o],fontsize=7.5); x.grid(False); x.tick_params(length=0); x.set_title(LAB[y],fontsize=8.5,loc='left')
    for s in x.spines.values(): s.set_visible(False)
    for i in range(10):
        for j in range(10):
            if i!=j: x.text(j,i,f'{Z[i,j]:.0f}',ha='center',va='center',fontsize=6.3,color='white' if Z[i,j]>.62*top else INK)
b=f.colorbar(im,ax=ax,shrink=.75,pad=.02); b.outline.set_visible(False); b.set_label('Gap between the two values (%)',fontsize=7.5); b.ax.tick_params(labelsize=7,length=0); save(f,'fig_team_similarity')
