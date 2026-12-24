"""Refits without a group of inputs. usage: refit_networks.py processes "group:years:seeds" ..."""
import sys,os; os.environ['OMP_NUM_THREADS']='1'; import lib
from lib import *; import io,contextlib,warnings; warnings.filterwarnings('ignore'); from concurrent.futures import ProcessPoolExecutor,as_completed
REC=['Batting record','Bowling record','Experience and fielding']; MK=['Base price','Last salary','Capped or not']
ST=['Team purse','Team squad and needs','Supply and demand for his role','Auction progress','Players left and league needs']
V={'nothing':[],'career record':REC,'all cricket':REC+['Home-venue fit','Role and style tags'],'record and CAPE':REC+['Home-venue fit'],'market labels':MK,'auction and squad state':ST,'squad state':ST[:3],'Role and style tags':['Role and style tags'],'Which team':[],'Home-venue fit':['Home-venue fit']}
def fit(y,s,name):
    path=f'{WORK}/fits/{y}_{s}_{name}.npz'
    if os.path.exists(path): return name,y,s,'had'
    ck=torch.load(f'{R}/checkpoints/M{y}_seed{s}.pt',weights_only=False); tr,va,enc,rc=pickle.load(open(CACHE[y],'rb')); m0,_=load_model(y,s); E=Ed(y,ck); G=groups(E); drop=[E.cols[i] for g in V[name] for i in G[g]]; frames=[]
    for f in (tr,va):
        a=dict(f.attrs); f=f.copy(); f[drop]=0.0; f.attrs=a; frames.append(f)
    T.config.clear(); T.config.update(copy.deepcopy(ck['config'])); T.config['training']['budget_steps']=ck['steps']
    from valuation_model.models import IntrinsicValuationNetwork as Tower; fw=Tower.forward
    if name=='Which team': Tower.forward=lambda self,p,a,t: fw(self,p,a,torch.zeros_like(t))
    try:
        with contextlib.redirect_stdout(io.StringIO()): r=T.train_from_prepared((*frames,enc,rc),seed=s)
        d=r['model'].eval(); X=E.X.copy(); q=r['train_dataset'].scalers
        g=T.normalise_prices(frames[1],T.price_scale(frames[1])); g=g[g.observation_type!='unknown'].reset_index(drop=True); assert (g.playerId.to_numpy()==E.f.playerId.to_numpy()).all()
        for b in BL: X[:,E.sl[b]]=g[E.cols[E.sl[b]]].fillna(0).to_numpy(np.float32) if b=='role_columns' else q[b].transform(g)
        o=fwd(d,E,X); S=Sim(E,2000); est,pc=S(o); os.makedirs(WORK+'/fits',exist_ok=True); torch.save(d.state_dict(),path.replace('.npz','.pt'))
        np.savez(path,est=est,pc=pc,act=S.act,base=S.base,nll=nll(E,o),**S.met(o)); return name,y,s,round(nll(E,o),4),{k:round(float(v),4) for k,v in S.met(o).items()}
    finally: Tower.forward=fw
if __name__=='__main__':
    J=[]
    for a in sys.argv[2:]: n,ys,ss=a.split(':'); J+=[(int(y),int(s),n) for s in ss.split(',') for y in ys.split(',')]
    with ProcessPoolExecutor(int(sys.argv[1])) as ex:
        for f in as_completed([ex.submit(fit,*j) for j in J]): print(*f.result(),flush=True)
