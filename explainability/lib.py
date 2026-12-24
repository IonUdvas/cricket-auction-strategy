"""Shared helpers. Every path comes from the environment:
  XAI_REPO   the repository checkout the networks were trained with
  XAI_RUN    the run's folder: cache/*.pkl and checkpoints/M{year}_seed{s}.pt
  XAI_WORK   scratch folder for intermediate files (created)
  XAI_OUT    output folder: tables/ figs/ war/ (created)
  XAI_HELD   optional: networks trained without one past auction, H{year}_without{auction}_seed{s}.pt (team_similarity.py)
  XAI_FEED   optional: the venue-impact feed folder; XAI_BBB: the ball-by-ball folder (venues.py)
  XAI_BUILD_2025, XAI_BUILD_2026   the headline build's id, needed only if cache/ holds more than one build for that year
"""
import os,sys; os.environ.setdefault('OMP_NUM_THREADS','1')
REPO,R,WORK,OUT=(os.environ[k].rstrip('/') for k in('XAI_REPO','XAI_RUN','XAI_WORK','XAI_OUT')); sys.path.insert(0,REPO)
for _d in(WORK+'/fits',OUT+'/tables',OUT+'/figs',OUT+'/war'): os.makedirs(_d,exist_ok=True)
import pickle,glob,copy,numpy as np,pandas as pd,torch
torch.set_num_threads(1)
import src.training as T
from valuation_model.models import ValuationModel
from valuation_model.losses import SharedEffectIntervalLoss
def _build(y):
    p=[f for f in sorted(glob.glob(f'{R}/cache/*val{y}*.pkl')) if os.environ.get(f'XAI_BUILD_{y}','') in f]
    if len(p)!=1: raise SystemExit(f'{y}: {len(p)} cached builds match, set XAI_BUILD_{y} to the headline build id: {p}')
    return p[0]
CACHE={y:_build(y) for y in(2025,2026)}
def able(f,up,base):
    """Which rows are teams that could bid. Reads the frame's could_bid. Without that column it falls back to the v7 labels, where a silent
    team bounded above base is one that could not bid. That is WRONG for labels that bound silent teams by the sale price, so it stops
    instead of guessing when it would drop more than 5% of the rows."""
    if 'could_bid' in f: return f['could_bid'].astype(bool).to_numpy()
    no=(f['observation_type']=='left').to_numpy()&(f['playsForTeam']!=f['team']).to_numpy()&(np.asarray(up,float)>np.asarray(base,float)*(1+1e-4)+1e-6)
    if no.mean()>.05: raise SystemExit(f'{no.mean():.0%} of rows look unable to bid: sale-price labels in a frame without could_bid')
    return ~no
def labelled(f,config):
    """the build with the labels the network was trained and scored on: data.silent_teams is applied after the build, not in it"""
    from input_creation_2.silent_teams import relabel_silent_teams
    return relabel_silent_teams(f,config['data'].get('silent_teams') or 'base_price')
def edition_rows(y=2026):
    """every labelled row up to auction y (training and held-out together), teams that could not bid removed, for the tables on real bids"""
    tr,va,*_=pickle.load(open(CACHE[y],'rb')); d=pd.concat([tr,va],ignore_index=True); d=d[d.observation_type!='unknown'].reset_index(drop=True)
    d=d[able(d,d.upper,d.basePrice)].reset_index(drop=True); d['lot']=pd.factorize(d.auction_year.astype(str)+'_'+d.playerId.astype(str))[0]
    d['bid']=(d.observation_type!='left').astype(float); d['won']=(d.playsForTeam==d.team).astype(float); return d
BL=['player_feature_columns','role_columns','team_state_columns','auction_state_columns']
def load_model(y,s):
    ck=torch.load(f'{R}/checkpoints/M{y}_seed{s}.pt',weights_only=False)
    m=ValuationModel.from_config(ck['config'],ck['dims']); m.load_state_dict(ck['state_dict']); return m.eval(),ck
class Ed:
    """held-out edition as scaled tensors; X = [player|role|team_state|auction_state], team separately"""
    def __init__(s,y,ck,split='val'):
        tr,va,enc,rc=pickle.load(open(CACHE[y],'rb')); f=va if split=='val' else tr
        attrs=dict(f.attrs); f=T.normalise_prices(labelled(f,ck['config']),T.price_scale(f)); f=f[f.observation_type!='unknown'].reset_index(drop=True)
        s.f=f; s.y=y; s.cols=[]; s.sl={}; parts=[]
        for b in BL:
            c=list(attrs[b]); 
            x=f[c].fillna(0).to_numpy(np.float32) if b=='role_columns' else ck['scalers'][b].transform(f)
            s.sl[b]=slice(len(s.cols),len(s.cols)+len(c)); s.cols+=c; parts.append(x)
        s.X=np.concatenate(parts,1); s.team=enc.get_encoder('team').transform(f.team).to_numpy()
        s.key=(f.auction_year.astype(str)+'_'+f.playerId.astype(str)).to_numpy()
        s.lot=pd.factorize(s.key)[0]; s.nl=s.lot.max()+1; s.scale=T.price_scale(f)
        s.lo=f.lower.to_numpy(float); s.up=f.upper.to_numpy(float); s.base=f.basePrice.to_numpy(float)*s.scale
        s.price=pd.to_numeric(f.auctionPrice,errors='coerce').to_numpy(float)*s.scale
        s.win=(f.playsForTeam==f.team).to_numpy()&np.isfinite(s.price); s.obs=f.observation_type.to_numpy()
        s.J=s.team
@torch.no_grad()
def fwd(m,E,X,team=None):
    t=lambda k:torch.from_numpy(X[:,E.sl[k]])
    o=m(t(BL[0]),t(BL[1]),torch.from_numpy(E.team if team is None else team).long(),t(BL[2]),t(BL[3]),lot_index=torch.from_numpy(E.lot))
    return {k:o[k].reshape(-1).numpy().astype(float) for k in('mu','log_phi','mu_effective','sigma','tau')}
def nll(E,o):
    t=lambda a:torch.tensor(np.asarray(a,float)); 
    return float(-SharedEffectIntervalLoss().lot_log_likelihood(t(o['mu_effective']),t(o['sigma']),t(o['tau']),torch.from_numpy(E.lot),t(E.lo),t(E.up))[0].sum()/len(E.f))
def groups(E):
    g={}
    P=E.sl['player_feature_columns']; Rr=E.sl['role_columns']; Tt=E.sl['team_state_columns']
    for i,c in enumerate(E.cols):
        ts='p' if i<P.stop else 'r' if i<Rr.stop else 't' if i<Tt.stop else 'a'
        g.setdefault(gname(ts,c),[]).append(i)
    g['Which team']=[]
    return g
def gname(ts,c):
    if ts=='r':return 'Role and style tags'
    if ts=='t':return 'Team purse' if c=='remaining_purse' else 'Supply and demand for his role' if c.startswith(('focus_supply','focus_demand','focus_scarcity','focus_n_','focus_sub')) else 'Team squad and needs'
    if ts=='a':return 'Auction progress' if c in('auction_order','players_completed','players_remaining') else 'Players left and league needs'
    for st,k in (('ctx_basePrice','Base price'),('last_salary','Last salary'),('age','Age'),('capped','Capped or not'),('ctx_isPlayerO','Overseas or not'),('venue_','Home-venue fit')):
        if c.startswith(st): return k
    if c.startswith(('bat_','exp_bat','recent_bat','ipl_bat')): return 'Batting record'
    if c.startswith(('bowl_','exp_bowl','recent_bowl','ipl_bowl')): return 'Bowling record'
    if not c.startswith(('exp_','ipl_','recent_','field_','has_')): raise SystemExit(f'new player column {c}: give it a group in lib.gname')
    return 'Experience and fielding'
def sold_mask(E):
    return E.obs!='x'
class Sim:
    """notebook's simulated auction, fixed common random numbers, reference-season money"""
    def __init__(s,E,n=1000,seed=0):
        el=able(E.f,E.up,E.base); r=np.random.default_rng(seed); s.L=[]
        for l in np.unique(E.lot[E.win]):
            i=np.where((E.lot==l)&el)[0]; w=np.where((E.lot==l)&E.win)[0][0]
            s.L.append((np.where(E.lot==l)[0],i,r.standard_normal((n,len(i))),r.standard_normal(n),E.base[w],E.price[w]))
        s.base=np.array([l[4] for l in s.L]); s.act=np.array([l[5] for l in s.L]); s.cont=s.act>s.base*(1+1e-6)
    def __call__(s,o,off=0.):
        e=[];p=[]
        for a,i,z,za,b,_ in s.L:
            v=o['mu_effective'][i]+o['sigma'][i]*z+o['tau'][a].mean()*za[:,None]-off; lb=np.log(b)
            if v.shape[1]>1: q=-np.partition(-v,1,1); t1,t2=q[:,0],q[:,1]
            else: t1,t2=v[:,0],np.full(len(v),-np.inf)
            k=t1>=lb
            if not k.any(): e.append(b);p.append(0.);continue
            e.append(np.exp(np.median(np.maximum(t2[k],lb)))); p.append((t2[k]>lb).mean())
        return np.array(e),np.array(p)
    def met(s,o):
        from scipy.stats import spearmanr,rankdata
        e,p=s(o); le=np.log(e/s.act); r=rankdata(p); n1=s.cont.sum(); n0=len(r)-n1
        return dict(mal=np.abs(le).mean(),mal_cont=np.abs(le[s.cont]).mean(),rho=spearmanr(e,s.act)[0],auc=(r[s.cont].sum()-n1*(n1+1)/2)/(n1*n0))
