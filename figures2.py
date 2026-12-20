from run import *
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#b4c5ce','axes.axisbelow':True})
data=pd.read_csv(out/'expansion.csv')
A,B,C='#174566','#008579','#cf6b31'
f,axes=plt.subplots(1,2,figsize=(8.5,3.1),layout='constrained',sharey=True)
for ax,k,other,baseline in zip(axes,['k','c'],['c','k'],[60,20]):
    a=data[(data.group=='val')&(data[other]==baseline)&(data.q==0)&(data.features==5)].sort_values(k)
    x=range(len(a));ax.plot(x,a.mrr,color=A,marker='o');ax.set_xticks(x,a[k]);ax.set_ylim(.59,.70)
    ax.grid(axis='y',color='#dae4ed');ax.set_xlabel('Candidate budget K' if k=='k' else 'RRF constant c')
    for i,v in enumerate(a.mrr):ax.text(i,v+.005,f'{v:.3f}',ha='center',fontsize=9,color=A)
axes[0].set_ylabel('Validation MRR')
f.savefig(out/'sensitivity.png',dpi=220);plt.close()
s=pd.read_csv(out/'stability2.csv').pivot(index='seed',columns='q',values='mrr')
diff=s[2]-s[0]
f,ax=plt.subplots(figsize=(8,2.65),layout='constrained')
ax.axhline(0,color=A,lw=1);ax.bar(diff.index,diff,color=[B if v>0 else C for v in diff]);ax.grid(axis='y',color='#dae4ed')
ax.set_xticks(range(20));ax.set(xlabel='Training subset seed',ylabel='MRR difference (q=2 minus q=0)')
f.savefig(out/'samples2.png',dpi=220);plt.close()
