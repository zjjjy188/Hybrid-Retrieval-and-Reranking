"""Run from project directory. The fixed index is visible to all splits."""
import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']: os.environ[key]='1'
import inspect,re,time,sys,platform
from pathlib import Path
import numpy as np, pandas as pd, sklearn, scipy
from sklearn.utils import all_estimators
from sklearn.feature_extraction.text import TfidfVectorizer,CountVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize,StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
out=Path('results');out.mkdir(exist_ok=True)
def save(df,n): df.to_csv(out/(n+'.csv'),index=False)
def extract():
    rows=[]
    for name,cls in all_estimators():
        first,body=inspect.getdoc(cls).split('\n',1)
        body=body.split('\nExamples\n')[0].split('\nSee Also\n')[0]
        title=re.sub(r'(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])',' ',name)
        rows.append([name,first,' '.join((title+' '+body).split())])
    return pd.DataFrame(rows,columns=['name','summary','text'])
df=extract();names=df.name.to_numpy();docs=df.text.tolist();N=len(df)
test=dict(line.split('|') for line in Path('questions.txt').read_text().splitlines())
idx=np.array([list(names).index(n) for n in test])
pool=np.random.default_rng(42).permutation(np.setdiff1d(np.arange(N),idx))
val,train=pool[:36],pool[36:]
df['split']='train';df.loc[val,'split']='val';df.loc[idx,'split']='test'
bad=df.summary.duplicated(False) | np.array([s.lower() in t.lower() for s,t in zip(df.summary,docs)])
assert set(np.flatnonzero(bad))<=set(train)
df.loc[bad,'split']='index_only'
train=train[~bad.to_numpy()[train]]
kw=dict(stop_words='english',token_pattern=r'(?u)\b\w+\b')
class Engine:
    def __init__(self,d):
        self.word=TfidfVectorizer(**kw);self.W=self.word.fit_transform(docs)
        self.char=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5));self.C=self.char.fit_transform(docs)
        self.svd=TruncatedSVD(d,random_state=42);self.Z=normalize(self.svd.fit_transform(self.W))
        self.count=CountVectorizer(**kw);A=self.count.fit_transform(docs).toarray()
        self.length=A.sum(1);freq=(A>0).sum(0)
        self.idf=np.log(1+(N-freq+.5)/(freq+.5))
        self.B=A*2.5/(A+1.5*(.25+.75*self.length[:,None]/self.length.mean()))*self.idf
    def features(self,q):
        x=self.word.transform(q)
        scores=[(x@self.W.T).toarray(),self.count.transform(q)@self.B.T,
                normalize(self.svd.transform(x))@self.Z.T,(self.char.transform(q)@self.C.T).toarray()]
        ranks=[scipy.stats.rankdata(-s,axis=1,method='average') for s in scores]
        return np.stack(scores+[sum(1/(60+r) for r in ranks)],axis=2)
def order(a):return np.argsort(-a,axis=1,kind='stable')
def ranks(a,y):return order(a).argsort(1)[np.arange(len(y)),y]+1
def metrics(r):
    return [np.mean(r<=1),np.mean(r<=5),np.mean(1/r),np.mean((r<=5)/np.log2(1+r))]
ids=['TF','BM25','LSA','Char','RRF']
def fit(e,train=train):
    X=e.features(df.summary.iloc[train]);p=order(X[:,:,4])[:,:20]
    x=X[np.arange(len(train))[:,None],p].reshape(-1,5);y=(p==train[:,None]).ravel()
    models={}
    for name,cols in [('LR',range(5)),('GB',range(5)),('noChar',[0,1,2]),('noLSA',[0,1,3]),('noRRF',[0,1,2,3])]:
        m=GradientBoostingClassifier(n_estimators=60,max_depth=2,learning_rate=.06,random_state=42) if name=='GB' else make_pipeline(StandardScaler(),LogisticRegression(class_weight='balanced',max_iter=1000))
        models[name]=(m.fit(x[:,cols],y),list(cols))
    return models,int(y.sum())
def predict(e,models,q):
    X=e.features(q);p=order(X[:,:,4]);top=p[:,:20]
    scores={k:X[:,:,j] for j,k in enumerate(ids)}
    z=X[np.arange(len(q))[:,None],top].reshape(-1,5)
    for key,(model,cols) in models.items():
        a=-p.argsort(1).astype(float)-1
        a[np.arange(len(q))[:,None],top]=model.predict_proba(z[:,cols])[:,1].reshape(-1,20)
        scores[key]=a
    return scores
def main():
    save(df,'corpus')
    dev=[]
    for d in [16,32,64,96,128]:
        e=Engine(d);dev.append([d,*metrics(ranks(e.features(df.summary.iloc[val])[:,:,2],val))])
    cols=['hit1','hit5','mrr','ndcg5']
    save(pd.DataFrame(dev,columns=['d']+cols),'dimensions')
    best=max(dev,key=lambda a:a[3])[0];e=Engine(best);models,pos=fit(e)
    print('d,positive, length, vocab',best,pos,np.percentile(e.length,[0,25,50,75,100]),e.W.shape,e.C.shape)
    print('duplicates, embedded',df.summary.duplicated().sum(),df.text.duplicated().sum(),sum(s.lower() in t.lower() for s,t in zip(df.summary,docs)))
    print('coef',models['LR'][0][-1].coef_)
    q=list(test.values())
    def perturb(s,drop):
        words=re.findall(r'\w+',s.lower());v=e.count.vocabulary_
        w=max((w for w in words if w in v and len(w)>=5),key=lambda w:e.idf[v[w]])
        i=len(w)//2
        return re.sub(r'\b'+w+r'\b','' if drop else w[:i]+w[i:i+2][::-1]+w[i+2:],s,count=1,flags=re.I)
    rows=[];details=[]
    for group,qs,y in [('dev',df.summary.iloc[val].tolist(),val),('summary',df.summary.iloc[idx].tolist(),idx),('scenario',q,idx),('typo',[perturb(s,False) for s in q],idx),('drop',[perturb(s,True) for s in q],idx)]:
        scores=predict(e,models,qs)
        for key,config in [('raw',{}),('stop',{'stop_words':'english'})]:
            vec=TfidfVectorizer(**config);D=vec.fit_transform(docs);scores[key]=(vec.transform(qs)@D.T).toarray()
        for k,a in scores.items():
            r=ranks(a,y);rows.append([group,k,*metrics(r),sum(r<=20)])
            for s,t,b,o in zip(qs,y,r,order(a)):
                details.append([group,k,s,names[t],b,*names[o[:5]]])
    results=pd.DataFrame(rows,columns=['group','method']+cols+['in20']);save(results,'metrics')
    detail=pd.DataFrame(details,columns=['group','method','query','target','rank','first','second','third','fourth','fifth']);save(detail,'rankings')
    print(results[results.group.isin(['scenario','dev'])].round(4).to_string(index=False))
    print('changed',sum(perturb(s,False)!=s for s in q))
    r=detail[detail.group=='scenario'].pivot(index='target',columns='method',values='rank')
    boot=[]
    for a,b in [('LR','RRF'),('GB','RRF'),('LR','Char'),('RRF','BM25')]:
        diff=(1/r[a]-1/r[b]).values
        ci=np.quantile(np.random.default_rng(42).choice(diff,(10000,len(r))).mean(1),[.025,.975])
        boot.append([a,b,diff.mean(),*ci,sum(diff>0),sum(diff==0),sum(diff<0)])
    save(pd.DataFrame(boot,columns=['a','b','delta','low','high','wins','ties','losses']),'bootstrap')
    subsets=[]
    for seed in range(10):
        sub=np.random.default_rng(seed).choice(train,106,replace=False)
        ms,_=fit(e,sub)
        for name,a in predict(e,{k:ms[k] for k in ['LR','GB']},q).items():
            if name in ['LR','GB']:subsets.append([seed,name,*metrics(ranks(a,idx))])
    save(pd.DataFrame(subsets,columns=['seed','method']+cols),'subsets')
    times=[]
    for k in ['TF','BM25','RRF','LR','GB']:
        for i,s in enumerate(q*4):
            start=time.perf_counter_ns()
            if k=='TF':order((e.word.transform([s])@e.W.T).toarray())
            elif k=='BM25':order(e.count.transform([s])@e.B.T)
            else:order(predict(e,{} if k=='RRF' else {k:models[k]},[s])[k])
            if i>=len(q):times.append([k,i,(time.perf_counter_ns()-start)/1e6])
    save(pd.DataFrame(times,columns=['method','i','ms']),'time')
    print(platform.platform(),sys.version,sklearn.__version__,np.__version__,pd.__version__,scipy.__version__)
if __name__=='__main__':main()
