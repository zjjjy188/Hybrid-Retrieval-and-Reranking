"""Stage II: disjoint retraining for a new scenario set, no old model reused."""
from run import *
extra=dict(s.split('|') for s in Path('extra.txt').read_text(encoding='utf8').splitlines())
new=np.array([list(names).index(k) for k in extra])
tr=np.setdiff1d(train,new)
assert len(new)==48 and len(tr)==85 and set(new)<=set(train)
assert not set(tr)&set(np.r_[idx,val,new])
def candidates(X,k=20,c=60,q=0):
    assert 4*q<=k and c>0
    rr=np.stack([scipy.stats.rankdata(-X[:,:,j],axis=1,method='average') for j in range(4)],axis=2)
    fusion=(1/(c+rr)).sum(axis=2)
    seq=order(fusion)
    kept=np.zeros_like(fusion,dtype=bool)
    for j in range(4):np.put_along_axis(kept,order(X[:,:,j])[:,:q],True,axis=1)
    # Fill only the slots left after deduplication. Preserve RRF order within each block.
    take=kept.copy()
    for i,row in enumerate(seq):
        take[i,row[~kept[i,row]][:k-kept[i].sum()]]=True
    assert (take.sum(1)==k).all()
    perm=np.argsort(~np.take_along_axis(take,seq,axis=1),axis=1,kind='stable')
    arr=np.take_along_axis(seq,perm,axis=1)
    feats=np.dstack((X[:,:,:4],fusion,1/rr))
    return arr,feats,kept.sum(1)
def design(X,k,c,q,nf):
    a,z,u=candidates(X,k,c,q)
    x=z[np.arange(len(X))[:,None],a[:,:k],:nf].reshape(-1,nf)
    return a,x,u
def learn(X,k,c,q,nf):
    a,x,_=design(X,k,c,q,nf)
    y=(a[:,:k]==tr[:,None]).ravel()
    m=make_pipeline(StandardScaler(),LogisticRegression(class_weight='balanced',max_iter=1000))
    return m.fit(x,y),int(y.sum())
def rankmodel(X,m,k,c,q,nf):
    a,x,u=design(X,k,c,q,nf)
    p=m.predict_proba(x)[:,1].reshape(len(X),k)
    a[:,:k]=np.take_along_axis(a[:,:k],order(p),axis=1)
    return a,u
def main():
    f=df.copy();f.loc[new,'split']='extra';save(f,'split2')
    dims=pd.read_csv(out/'dimensions.csv')
    e=Engine(int(dims.loc[dims.mrr.idxmax(),'d']))
    T=e.features(df.summary.iloc[tr])
    V=e.features(df.summary.iloc[val])
    rows=[];detail=[]
    def evaluate(group,X,y,k,c,q,nf):
        model,pos=learn(T,k,c,q,nf)
        a,u=rankmodel(X,model,k,c,q,nf)
        r=a.argsort(axis=1)[np.arange(len(y)),y]+1
        base=order(X[:,:,4])
        churn=[len(set(v[:k])-set(w[:k])) for v,w in zip(a,base)]
        for i,t in enumerate(y):
            detail.append([group,k,c,q,nf,names[t],r[i],names[a[i,0]],u[i],churn[i]])
        rows.append([group,k,c,q,nf,pos,sum(r<=k),*metrics(r),np.mean(churn)])
        return r
    cols=['group','k','c','q','features','positive','covered','hit1','hit5','mrr','ndcg5','changed']
    # All single-factor sensitivity analyses are validation-only.
    for k,c in [(5,60),(10,60),(30,60),(40,60),(20,1),(20,10),(20,30),(20,100)]:
        evaluate('val',V,val,k,c,0,5)
    def grid(group,X,y):
        return {(q,nf):evaluate(group,X,y,20,60,q,nf) for q in [0,2,3,5] for nf in [5,9]}
    dev=grid('val',V,val)
    # Predefined selection: maximize validation coverage, then MRR, then prefer smaller quota.
    qstar=max([2,3,5],key=lambda q:(sum(dev[q,5]<=20),np.mean(1/dev[q,5]),-q))
    print('selected quota',qstar)
    save(pd.DataFrame(rows,columns=cols),'dev2')
    (out/'quota.txt').write_text(str(qstar))
    X=e.features(list(extra.values()))
    hold=grid('extra',X,new)
    save(pd.DataFrame(rows,columns=cols),'expansion')
    save(pd.DataFrame(detail,columns=['group','k','c','q','features','target','rank','first','unique','changed']),'detail2')
    single=pd.DataFrame({key:ranks(X[:,:,j],new) for j,key in enumerate(ids)})
    single.insert(0,'target',names[new]);save(single,'singles')
    comp=[]
    for q,nf in [(qstar,5),(0,9),(qstar,9)]:
        a,b=hold[q,nf],hold[0,5];diff=1/a-1/b
        ci=np.quantile(np.random.default_rng(42).choice(diff,(10000,len(a))).mean(1),[.025,.975])
        comp.append([q,nf,sum(a<b),sum(a==b),sum(a>b),sum((a<=20)&(b>20)),sum((a>20)&(b<=20)),diff.mean(),*ci])
    save(pd.DataFrame(comp,columns=['q','features','win','tie','loss','added','lost','delta','lo','hi']),'paired2')
    print(pd.DataFrame(rows,columns=cols).round(4).to_string(index=False))
    print(comp)
if __name__=='__main__':main()
