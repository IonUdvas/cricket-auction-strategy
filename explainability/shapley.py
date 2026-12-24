"""Shapley shares of one network. usage: shapley.py year seed 150 150"""
import sys
from lib import *; import warnings; warnings.filterwarnings('ignore')
y,s,NP,NM=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4])
m,ck=load_model(y,s); E=Ed(y,ck); S=Sim(E,600); G=groups(E); names=list(G); K=len(names)
rng=np.random.default_rng(100+s); n=len(E.f); nt=10
row={(l,t):i for i,(l,t) in enumerate(zip(E.lot,E.team))}
tab=np.full((E.nl,nt),-1); tab[E.lot,E.team]=np.arange(n)
first=[np.where(tab[l]>=0)[0] for l in range(E.nl)]
def donors():
    # one donor lot per lot, same team's row there (any team's row if that one is unknown)
    d=rng.permutation(E.nl); r=tab[d[E.lot],E.team].copy(); bad=np.where(r<0)[0]
    for i in bad: r[i]=tab[d[E.lot[i]],rng.choice(first[d[E.lot[i]]])]
    return r
def teamperm():
    p=np.array([rng.permutation(nt) for _ in range(E.nl)]); return p[E.lot,E.team]
A=np.zeros((K,n)); met=[]; base=np.zeros(n)
for it in range(NP):
    r=donors(); X=E.X[r].copy(); tm=teamperm(); o=fwd(m,E,X,tm); v=o['mu_effective']; base+=v
    do=it<NM
    if do: q=[dict(nll=nll(E,o),**S.met(o))]
    order=rng.permutation(K)
    for g in order:
        if names[g]=='Which team': tm=E.team
        else: X[:,G[names[g]]]=E.X[:,G[names[g]]]
        o=fwd(m,E,X,tm); A[g]+=o['mu_effective']-v; v=o['mu_effective']
        if do: q.append(dict(nll=nll(E,o),**S.met(o)))
    if do:
        for j,g in enumerate(order): met.append(dict(group=names[g],**{k:q[j+1][k]-q[j][k] for k in q[0]}))
        met.append(dict(group='_empty',**q[0]))
A/=NP
np.savez_compressed(f'{WORK}/shap_{y}_{s}.npz',A=A,names=np.array(names),base=base/NP)
M=pd.DataFrame(met); a=M.groupby('group').mean(); a.columns=['m_'+c for c in a]; b=M.groupby('group').sem(); b.columns=['se_'+c for c in b]
a.join(b).to_csv(f'{WORK}/sage_{y}_{s}.csv')
print(y,s,'done'); sys.exit()
res=[]; o0=fwd(m,E,E.X); b0=dict(nll=nll(E,o0),**S.met(o0))
units=[('group',k,G[k]) for k in names]+[('feature',c,[i]) for i,c in enumerate(E.cols)]
for kind,k,idx in units:
    d=[]; dv=[]
    for _ in range(20):
        r=donors(); X=E.X.copy(); tm=None
        if k=='Which team': tm=teamperm()
        else: X[:,idx]=E.X[r][:,idx]
        o=fwd(m,E,X,tm); d.append(dict(nll=nll(E,o),**S.met(o))); dv.append(np.abs(o['mu_effective']-o0['mu_effective']).mean())
    d=pd.DataFrame(d)-pd.Series(b0); res.append(dict(kind=kind,name=k,shift=np.mean(dv),**d.mean().to_dict(),nll_sd=d.nll.std()))
pd.DataFrame(res).to_csv(f'{WORK}/perm_{y}_{s}.csv',index=False); print(y,s,'done',b0)
