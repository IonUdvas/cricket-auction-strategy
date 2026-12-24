"""table of the refits: change in price error with a 95% bootstrap interval over lots"""
from lib import *
V=['nothing','career record','Home-venue fit','record and CAPE','market labels','Role and style tags','auction and squad state','Which team','all cricket']; R=[]; rng=np.random.default_rng(0)
g=lambda y,s,n:np.load(f'{WORK}/fits/{y}_{s}_{n}.npz')
def err(z): return np.abs(np.log(z['est']/z['act']))
for n in V[1:]:
    for y in(2025,2026):
        if not all(os.path.exists(f'{WORK}/fits/{y}_{s}_{k}.npz') for s in range(3) for k in(n,'nothing')): continue
        a=[g(y,s,n) for s in range(3)]; b=[g(y,s,'nothing') for s in range(3)]; d=np.mean([err(p)-err(q) for p,q in zip(a,b)],0); B=[d[rng.integers(0,len(d),len(d))].mean() for _ in range(4000)]; lo,hi=np.percentile(B,[2.5,97.5])
        dn=[1000*(float(p['nll'])-float(q['nll'])) for p,q in zip(a,b)]; da=[float(q['auc'])-float(p['auc']) for p,q in zip(a,b)]
        R.append(dict(without=n,year=y,price_error_change=d.mean(),low=lo,high=hi,nll_change_x1000=np.mean(dn),nll_min=min(dn),nll_max=max(dn),war_auc_lost=np.mean(da),auc_min=min(da),auc_max=max(da)))
R=pd.DataFrame(R).round(4); R.to_csv(OUT+'/tables/refits_three_seeds.csv',index=False); print(R.to_string())
F=pd.DataFrame([dict(year=y,price_error=np.mean([err(g(y,s,'nothing')).mean() for s in range(3)]),nll=np.mean([float(g(y,s,'nothing')['nll']) for s in range(3)]),war_auc=np.mean([float(g(y,s,'nothing')['auc']) for s in range(3)])) for y in(2025,2026)]).round(4); F.to_csv(OUT+'/tables/refits_full_network.csv',index=False); print(F.to_string())
