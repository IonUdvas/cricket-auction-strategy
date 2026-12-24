import os,numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, os, sys, glob
WORK,OUTD=os.environ['XAI_WORK'].rstrip('/'),os.environ['XAI_OUT'].rstrip('/'); OUT=OUTD+'/figs'
BLUE,ORANGE,AQUA,GREY,INK,INK2='#257de0','#f47230','#00b894','#9a9a9a','#191919','#666666'
plt.rcParams.update({'font.family':'serif','font.size':8.5,'axes.edgecolor':'#bbbbbb','axes.labelcolor':INK,'xtick.color':INK2,'ytick.color':INK,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.color':'#e6e6e6','grid.linewidth':.6,'axes.axisbelow':True,'legend.frameon':False,'savefig.bbox':'tight'})
C={2025:BLUE,2026:ORANGE}; L={2025:'2025 mega auction',2026:'2026 mini auction'}
def save(f,n): f.savefig(f'{OUT}/{n}.pdf'); f.savefig(f'{OUT}/{n}.png',dpi=200); plt.close(f)
def directions():
    a=pd.read_csv(WORK+'/direction.csv'); b=pd.read_csv(WORK+'/direction_b.csv'); b['expected']=1; t=pd.read_csv(WORK+'/teams.csv'); t=t[t.team=='KKR'].assign(test='KKR',kind='team',expected=0); D=pd.concat([a,b,t])
    R=[('Market and squad',None),('Base price: 50 to 200 lakh','Base price: 50 to 200 lakh','set'),('Uncapped to capped','Uncapped to capped','set'),('Last salary: 50 to 1,000 lakh','Last salary: 50 to 1,000 lakh','set'),('IPL balls last season: 0 to 300','IPL balls last season: 0 to 300','set'),('Team short of his role: 0 to 2 players','Team short of his role: 0 to 2 players','set'),('Team purse: 1,000 to 6,000 lakh','Team purse: 1,000 to 6,000 lakh','set'),('Team already has his role: 0 to 3 players','Team already has his role: 0 to 3 players','set'),('Age: 23 to 33','Age: 23 to 33','set'),
       ('Playing record, 1 SD better',None),('Batting strike rate','bat_strike_rate','all, CAPE too'),('Batting average','bat_average','all, CAPE too'),('Wickets per 24 balls','bowl_wickets_per_24','all, CAPE too'),('Economy','bowl_economy','all, CAPE too'),('Economy, CAPE rating held fixed','Bowler: economy 1 SD better','record moves with it'),
       ('Home ground and team name',None),('Bowler suits the home grounds, 1 SD','Suits the home grounds 1 SD better (bowl)','venue'),('Batter suits the home grounds, 1 SD','Suits the home grounds 1 SD better (bat)','venue'),('Team is KKR, not the average team','KKR','team')]
    E_={'Base price: 50 to 200 lakh':'up','Uncapped to capped':'up','Last salary: 50 to 1,000 lakh':'up','IPL balls last season: 0 to 300':'up','Team short of his role: 0 to 2 players':'up','Team purse: 1,000 to 6,000 lakh':'up','Team already has his role: 0 to 3 players':'down','Age: 23 to 33':'down','Batting strike rate':'up','Batting average':'up','Wickets per 24 balls':'up','Economy':'up','Economy, CAPE rating held fixed':'either','Bowler suits the home grounds, 1 SD':'up','Batter suits the home grounds, 1 SD':'up','Team is KKR, not the average team':'either'}
    f,ax=plt.subplots(figsize=(6.6,4.5)); y=0; tk=[];tl=[]; rows=[]
    for r in R:
        if r[1] is None: y-=.35; ax.text(-.02,y,r[0],transform=ax.get_yaxis_transform(),ha='right',va='center',fontweight='bold',fontsize=8.5,color=INK); y-=1; continue
        q=D[(D.test==r[1])&(D.kind==r[2])]; assert len(q)==6,(r,len(q))
        for yr,dy in((2025,.17),(2026,-.17)):
            e=q[q.year==yr].effect; ax.plot([e.min(),e.max()],[y+dy]*2,color=C[yr],lw=2,solid_capstyle='round'); ax.plot(e.mean(),y+dy,'o',ms=5.5,color=C[yr],mec='white',mew=.5,label=L[yr] if not tk else None)
            rows.append(dict(change=r[0],expected=E_[r[0]],year=yr,pct=100*(np.exp(e.mean())-1),low=100*(np.exp(e.min())-1),high=100*(np.exp(e.max())-1),share_rows_expected=q[q.year==yr].share_expected.mean() if 'share_expected' in q else np.nan))
        ax.text(1.02,y,E_[r[0]],transform=ax.get_yaxis_transform(),va='center',fontsize=8,color=INK2); tk.append(y); tl.append(r[0]); y-=1
    ax.text(1.02,.05,'Expected',transform=ax.get_yaxis_transform(),va='center',fontsize=8,color=INK2)
    ax.axvline(0,color=INK2,lw=.9); ax.set_yticks(tk,tl); ax.tick_params(axis='y',length=0); ax.grid(axis='y',visible=False); g=[-40,-20,0,25,50,100]; ax.set_xticks(np.log1p(np.array(g)/100),[f'{v:+d}%'.replace('-','−') if v else '0' for v in g]); ax.set_ylim(y+.5,.4); ax.set_xlabel('Change in the valuation')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,1.09),ncol=2,handletextpad=.3); save(f,'fig_explain_directions'); pd.DataFrame(rows).round(3).to_csv(OUTD+'/tables/directions.csv',index=False)
def shares():
    S=[]
    for y in(2025,2026):
        for s in range(3):
            z=np.load(f'{WORK}/shap_{y}_{s}.npz'); A=z['A']; n=[str(x) for x in z['names']]; import lib; m,ck=lib.load_model(y,s); E=lib.Ed(y,ck); a=pd.DataFrame(A.T,columns=n); w=a-a.groupby(E.lot).transform('mean'); 
            for g in n: S.append(dict(year=y,seed=s,group=g,value=a[g].abs().mean()/a.abs().mean().sum(),gaps=w[g].abs().mean()/w.abs().mean().sum()))
    S=pd.DataFrame(S); S.to_csv(OUTD+'/tables/shares_by_seed.csv',index=False); return S
WAR=OUTD+'/war'
def war():
    v=pd.read_csv(f'{WAR}/war_explain_shapley_log_loss.csv',index_col=0); e=pd.read_csv(f'{WAR}/war_explain_effects.csv',index_col=0); Y=['2022','2023','2024','2025','2026']
    f,ax=plt.subplots(1,2,figsize=(7.3,3.2),gridspec_kw={'width_ratios':[1,1.15],'wspace':1.14}); N={'market':'Market inputs','auction so far':'Auction so far','player':'Player','network':'Network values'}; v=v.loc[['market','network','auction so far','player']]
    yy=np.arange(len(v))[::-1]; ax[0].barh(yy,v['mean'],.36,color=BLUE,label='Mean, 95% interval'); ax[0].hlines(yy,v.low,v.high,color=INK,lw=1); 
    for i,g in zip(yy,v.index): ax[0].plot(v.loc[g,Y],[i-.3]*5,'o',ms=3.6,color=INK2,mec='white',mew=.5,label='One auction' if i==yy[0] else None,zorder=3)
    ax[0].axvline(0,color=INK2,lw=.9); ax[0].set_yticks(yy,[N[g] for g in v.index]); ax[0].set_xlabel('Fall in log loss'); ax[0].set_title('(a) what each group adds',fontsize=8.5,loc='left'); ax[0].legend(fontsize=7.2,loc='upper center',bbox_to_anchor=(.35,-.2),ncol=2,handletextpad=.4,columnspacing=1); ax[0].set_ylim(-.6,3.4)
    F={'progress':'Later in the auction','has_rich2':'A second team can pay','log_rich2':'Second-richest team’s money','log_base':'Base price','share_contested_so_far':'Share of wars so far','min_base_indian':'Indian at the lowest base price','overseas':'Overseas','pl_age':'Age','nn_top1':"Network: highest value",'nn_top2':"Network: second-highest value",'pl_strike_rate':'Batting strike rate','pl_log_salary':'Last salary','nn_war_size':'Network: war size','n_eligible':'Teams that can bid','needy':'Teams short of his role','pl_capped':'Capped'}
    t=e.drop(index='has_rich2').copy(); t=t.reindex(t['mean'].abs().sort_values(ascending=False).index).head(11); k=np.arange(len(t))[::-1]
    for i,n in zip(k,t.index): ax[1].plot([t.loc[n,Y].min(),t.loc[n,Y].max()],[i,i],color=BLUE,lw=2,solid_capstyle='round'); ax[1].plot(t.loc[n,'mean'],i,'o',ms=5.5,color=BLUE,mec='white',mew=.5)
    ax[1].axvline(0,color=INK2,lw=.9); ax[1].set_yticks(k,[F.get(n,n) for n in t.index]); ax[1].set_xlabel('Change in log odds of a war per 1 SD'); ax[1].set_title('(b) largest effects',fontsize=8.5,loc='left')
    for x in ax: x.tick_params(axis='y',length=0); x.grid(axis='y',visible=False)
    save(f,'fig_explain_war')
def sharesfig():
    S=pd.read_csv(OUTD+'/tables/shares_by_seed.csv'); G=[('Squad needs and purse',['Team squad and needs','Team purse','Supply and demand for his role']),('Auction progress, league needs',['Auction progress','Players left and league needs']),('Experience, IPL play, fielding',['Experience and fielding']),('Bowling record',['Bowling record']),('Batting record',['Batting record']),('CAPE rating at the home grounds',['Home-venue fit']),('Base price, capped, last salary',['Base price','Capped or not','Last salary']),('Role and style tags',['Role and style tags']),('Age, overseas',['Age','Overseas or not']),('Team name',['Which team'])]
    m={x:n for n,g in G for x in g}; assert set(S.group)==set(m); q=S.assign(g=S.group.map(m)).groupby(['year','seed','g'])[['value','gaps']].sum().reset_index(); names=[n for n,_ in G]
    f,ax=plt.subplots(1,2,figsize=(7,3.7),sharey=True,gridspec_kw={'wspace':.08}); yy=np.arange(len(G))[::-1]
    for a,c,t in((ax[0],'value','(a) share of a valuation'),(ax[1],'gaps','(b) share of the gaps between teams on a lot')):
        for y,d in((2025,.19),(2026,-.19)):
            p=q[q.year==y].pivot(index='g',columns='seed',values=c).loc[names]*100; a.barh(yy+d,p.mean(axis=1),.33,color=C[y],label=L[y]); a.hlines(yy+d,p.min(axis=1),p.max(axis=1),color=INK,lw=.9)
            for i,v,hi in zip(yy+d,p.mean(axis=1),p.max(axis=1)): a.text(hi+.6,i,f'{v:.0f}' if v>=.95 else f'{v:.1f}',va='center',fontsize=6.8,color=INK2)
        a.set_title(t,fontsize=8.5,loc='left'); a.set_xlabel('%'); a.grid(axis='y',visible=False); a.tick_params(axis='y',length=0); a.set_xlim(0)
    ax[0].set_yticks(yy,names); h,l=ax[0].get_legend_handles_labels(); f.legend(h,l,loc='upper center',ncol=2,bbox_to_anchor=(.5,1.02)); save(f,'fig_explain_shares'); q.groupby(['g','year'])[['value','gaps']].agg(['mean','min','max']).round(4).to_csv(OUTD+'/tables/shares_grouped.csv'); print((q.groupby(['g','year'])[['value','gaps']].mean().unstack()*100).round(1).loc[names].to_string())
if __name__=='__main__': 
    for n in sys.argv[1:]: globals()[n]()
