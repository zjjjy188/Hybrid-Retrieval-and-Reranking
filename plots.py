from run import *
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#b4c5ce','axes.labelcolor':'#28465e','xtick.color':'#27445e','ytick.color':'#27445e','axes.axisbelow':True})
A,B,C,D='#154668','#008579','#d67437','#96b7c7'
def start(height=3.1):
    fig,ax=plt.subplots(figsize=(8.1,height),layout='constrained');ax.grid(axis='y',color='#e2eaf0');ax.tick_params(length=0);return ax
def end(n):
    plt.savefig(out/(n+'.png'),dpi=215);plt.close()
def read(n):return pd.read_csv(out/(n+'.csv'))
m=read('metrics').set_index(['group','method']);rr=read('rankings')
base=ids+['LR','GB']
def data(g,k='mrr',sel=base):return m.loc[g].loc[sel,k].values
def bars(n,labels,series,yl,lim=None):
    ax=start();w=.78/len(series)
    for i,(label,values) in enumerate(series):
        ax.bar(np.arange(len(labels))+(i-(len(series)-1)/2)*w,values,width=w*.93,color=[A,B,C][i],label=label)
    ax.set_xticks(range(len(labels)),labels);ax.set_ylabel(yl)
    if lim:ax.set_ylim(0,lim)
    if len(series)>1:ax.legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,1),frameon=False)
    end(n)
x=CountVectorizer(**kw).fit_transform(docs).sum(1).A1
ax=start();ax.hist(x,bins=np.arange(0,1300,75),color=A,edgecolor='white');ax.axvline(325,color=C,ls='--',label='Median = 325');ax.legend(frameon=False);ax.set(xlabel='Tokens per document',ylabel='Documents');end('length')
d=read('dimensions');ax=start()
for k,c in [('mrr',A),('hit5',B),('hit1',C)]:ax.plot(d.d,d[k],marker='o',color=c,label=k.upper())
ax.set_xticks(d.d);ax.set(xlabel='SVD dimensions',ylabel='Validation score');ax.legend(frameon=False,ncol=3);end('dimension')
bars('results',base,[(k,data('scenario',k)) for k in ['hit1','hit5','mrr']],'Scenario score',.8)
bars('paired',base,[('Summary',data('summary')),('Scenario',data('scenario'))],'MRR',.7)
a=rr.query("group=='scenario'").pivot(index='target',columns='method',values='rank')
ax=start()
for k,c in zip(['BM25','Char','RRF','LR'],[A,C,D,B]):
    ax.step(range(1,21),[(a[k]<=i).sum() for i in range(1,21)],where='post',label=k,color=c,lw=2)
ax.set(xlabel='Rank cutoff',ylabel='Targets found',xticks=[1,3,5,10,15,20]);ax.legend(frameon=False,ncol=4,loc='lower right');end('curve')
ax=start();b=read('bootstrap')
for i,t in b.iterrows():
    ax.plot([t.low,t.high],[3-i]*2,lw=3,color=D);ax.scatter(t.delta,3-i,color=B if t.low>0 else A,s=65)
ax.axvline(0,ls='--',color=C);ax.set_yticks(range(4),(b.a+' minus '+b.b)[::-1]);ax.set(xlabel='Paired difference in MRR  /  95% bootstrap interval',ylim=(-.6,3.6));end('ci')
bars('stress',base,[(g,data(g)) for g in ['scenario','typo','drop']],'MRR',.65)
ax=start();s=read('subsets')
for k,c in zip(['LR','GB'],[B,A]):ax.plot(range(10),s[s.method==k].mrr,marker='o',label=k,color=c)
ax.legend(ncol=2,frameon=False,loc='lower left');ax.set(xlabel='Training subset seed',ylabel='Scenario MRR',xticks=range(10),ylim=(.48,.58));end('seeds')
t=read('time').groupby('method').ms;sel=['TF','BM25','RRF','LR','GB']
bars('latency',sel,[(k,t.quantile(v)[sel]) for k,v in [('Median',.5),('P95',.95)]],'Milliseconds per query')
ax=start(3.5);z=a[a.RRF!=a.LR].sort_values('RRF');ax.grid(False);ax.set_xticks([1,5,10,15,20]);ax.grid(axis='x',color='#e2eaf0')
for i,(k,row) in enumerate(z.iterrows()):ax.plot([row.RRF,row.LR],[i,i],c=D,lw=2)
for k,c in [('RRF',A),('LR',C)]:ax.scatter(z[k],range(len(z)),s=47,c=c,label=k)
ax.set_yticks(range(len(z)),z.index);ax.set_xlabel('Rank (lower is better)');ax.legend(frameon=False,ncol=2,loc='lower center',bbox_to_anchor=(.5,1));end('changes')
ax=start();sel=['LR','noChar','noLSA','noRRF'];plt.close()
bars('ablation',sel,[('Summary',data('summary',sel=sel)),('Scenario',data('scenario',sel=sel))],'MRR',.75)
