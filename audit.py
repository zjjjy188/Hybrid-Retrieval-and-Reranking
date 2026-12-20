"""Post hoc query-level diagnostics. No model selection."""
from run import *
r=pd.read_csv(out/'rankings.csv')
a=r.query("group=='scenario'").pivot(index='target',columns='method',values='rank')
print('complementarity');print(pd.crosstab(a.BM25<=5,a.Char<=5))
print('BM25 and RRF');print(pd.crosstab(a.BM25<=20,a.RRF<=20))
t=r.query("method=='LR' and group in ['scenario','summary']").pivot(index='target',columns='group',values='rank')
print(pd.crosstab(t.summary<=5,t.scenario<=5))
print('summary vs scenario',sum(t.summary<t.scenario),sum(t.summary>t.scenario))
print('queries containing contiguous class name',[(n,s) for n,s in zip(names[idx],df.summary.iloc[idx]) if n.lower() in s.lower()])
for target in ['VarianceThreshold','Ridge','RandomizedSearchCV','PolynomialFeatures','ColumnTransformer']:
    print(r[(r.method=='BM25')&(r.target==target)&(r.group.isin(['scenario','drop']))][['query','rank','first']].to_string(index=False))
assert len(r)==2160 and not r.duplicated(['group','target','method']).any()
for (group,method),g in r.groupby(['group','method']):
    record=pd.read_csv(out/'metrics.csv').query('group==@group and method==@method')
    assert np.allclose(metrics(g['rank'].values),record[['hit1','hit5','mrr','ndcg5']].values[0])
print('All 60 aggregate rows verified.')
engine=Engine(128)
bm=r.query("method=='BM25'").pivot(index='target',columns='group',values='rank').dropna(subset=['scenario'])
print('Same BM25 target ranks after typo and deletion:',sum(bm.typo==bm['drop']))
row=r.query("method=='BM25' and group=='drop' and target=='VarianceThreshold'").iloc[0]
scores=engine.features([row['query']])[0,:,1]
print('VarianceThreshold score and zero ties', scores[list(names).index('VarianceThreshold')],sum(scores==0))
