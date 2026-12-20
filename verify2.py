"""Cross the training and inference candidate policies with frozen five-feature models."""
from extend import *
m=pd.read_csv(out/'expansion.csv')
detail=pd.read_csv(out/'detail2.csv')
for row in m.itertuples():
    group=detail[(detail.group==row.group)&(detail.k==row.k)&(detail.c==row.c)&(detail.q==row.q)&(detail.features==row.features)]
    assert len(group)==group.target.nunique()==(36 if row.group=='val' else 48)
    r=group['rank'].to_numpy()
    assert (r<=row.k).sum()==row.covered
    assert np.allclose(metrics(r),[row.hit1,row.hit5,row.mrr,row.ndcg5])
e=Engine(128)
T=e.features(df.summary.iloc[tr]);X=e.features(list(extra.values()))
quota=int((out/'quota.txt').read_text())
rows=[]
for trainq in [0,quota]:
    model,_=learn(T,20,60,trainq,5)
    for testq in [0,quota]:
        a,u=rankmodel(X,model,20,60,testq,5)
        assert np.all(np.sort(a,axis=1)==np.arange(N))
        for j in range(4):
            assert all(set(o[:testq])<=set(b[:20]) for o,b in zip(order(X[:,:,j]),a))
        r=a.argsort(axis=1)[np.arange(len(X)),new]+1
        rows.append([trainq,testq,sum(r==1),sum(r<=5),sum(r<=20),*metrics(r)[2:]])
cross=pd.DataFrame(rows,columns=['train_q','test_q','first','top5','top20','mrr','ndcg5'])
save(cross,'cross');print(cross)
t=detail.query("group=='extra' and features==5").pivot(index='target',columns='q',values='rank')
print(t[t.nunique(axis=1)>1])
print(detail.query("group=='extra' and q==2 and features==5 and changed>0")[['target','changed']])
s=pd.read_csv(out/'singles.csv')
for k in ids:print(k,metrics(s[k].values))
print('Verified all',len(m),'configurations and',len(detail),'records.')
# Post-hoc paired sensitivity analysis: subsample 68 of 85 queries; keep every test item.
import extend
subrows=[]
for seed in range(20):
    ii=np.random.default_rng(seed).choice(len(tr),68,replace=False)
    extend.tr=tr[ii]
    for policy in [0,quota]:
        model,pos=learn(T[ii],20,60,policy,5)
        a,_=rankmodel(X,model,20,60,policy,5)
        r=a.argsort(axis=1)[np.arange(len(X)),new]+1
        subrows.append([seed,policy,pos,*metrics(r)])
extend.tr=tr
sub=pd.DataFrame(subrows,columns=['seed','q','positive','hit1','hit5','mrr','ndcg5'])
save(sub,'stability2')
pairs=sub.pivot(index='seed',columns='q',values='mrr')
diff=pairs[quota]-pairs[0]
print('MRR delta across 20 paired samples',diff.describe(),sum(diff>0),sum(diff==0),sum(diff<0))
print('New training positives',names[tr[(design(T,20,60,2,5)[0][:,:20]==tr[:,None]).any(1)&~(design(T,20,60,0,5)[0][:,:20]==tr[:,None]).any(1)]])
