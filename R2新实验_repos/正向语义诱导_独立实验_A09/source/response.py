from collections import Counter
import math
import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.special import expit,logsumexp,softmax
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize
from library import norm,words

def cv(vocab=None):
    return CountVectorizer(vocabulary=vocab,max_features=4500,ngram_range=(1,2),lowercase=False,token_pattern=r"\b[a-z0-9]+\b",dtype=np.int32)
class Encoder:
    def __init__(self,words_,idf):
        self.cv=cv({w:i for i,w in enumerate(words_)})
        self.idf=idf
        self.mass={w:float(v/max(idf)) for w,v in zip(words_,idf,strict=True)}
    @classmethod
    def fit(cls,bank):
        seq=[norm(t) for d,l in bank for t in d["bodies"]+d["headings"]+[q for pair in d["queries"] for q in pair]]
        v=cv()
        x=v.fit_transform(seq)
        idf=(1+np.log((1+len(seq))/(1+np.asarray((x>0).sum(axis=0)).ravel()))).astype(np.float32)
        names=v.get_feature_names_out().tolist()
        return cls(names,idf),names
    def encode(self,texts):
        x=self.cv.transform([norm(i) for i in texts]).astype(np.float32)
        x.data=(1+np.log(x.data))*self.idf[x.indices]
        return normalize(x,copy=False).tocsr()
    def rarity(self,t):
        w=words(t)
        return sum(self.mass.get(s,1.) for s in w)/max(1,len(w))

def z(x):
    x=np.asarray(x,dtype=np.float64)
    std=x.std(axis=1,keepdims=True)
    return (x-x.mean(axis=1,keepdims=True))/np.where(std>1e-10,std,1.)
def bnd(x):return np.clip(z(x),-3,3)/3
def geo(x,y):return np.sqrt((x+.001)*(y+.001))-.001
def kernel(k):return (k+k*k)*.5
def bm25(nodes,queries):
    b=[Counter(words(s)) for s in nodes]
    n=len(b)
    df=Counter(w for bag in b for w in bag)
    lengths=np.array([sum(x.values()) for x in b])
    sat=1.2*(.25+.75*lengths/max(1,lengths.mean()))
    scores=[]
    for text in queries:
        sc=np.zeros(n)
        for w,k in Counter(words(text)).items():
            if df[w]:
                tf=np.array([bg[w] for bg in b])
                sc+=k*math.log1p((n-df[w]+.5)/(df[w]+.5))*2.2*tf/(tf+sat)
        scores.append(sc)
    return np.stack(scores)

def train_matrix(bank,enc):
    curr,prev,target,weight,vocab=[],[],[],[],set()
    for d,l in bank:
        xx=(enc.encode(d["bodies"])+enc.encode(d["headings"]))*0.5
        total=np.asarray(xx.sum(axis=0)).ravel()
        for (a,b),g in zip(d["queries"],l["gold"],strict=True):
            t=np.asarray(xx[g].sum(axis=0)).ravel()
            target.append(sparse.csr_matrix(t/len(g)-(total-t)/(xx.shape[0]-len(g))))
            curr.append(a)
            prev.append(b)
            vocab.update((norm(a),norm(b)))
            weight.append(0.5/len(l["gold"]))
    return enc.encode(curr),enc.encode(prev),sparse.vstack(target).tocsr(),np.asarray(weight,dtype=np.float64),sorted(vocab)

def fit_mapping(pre,enc,seed):
    cur,prev,y,weight,terms=pre
    r=np.random.default_rng(seed)
    ids=np.sort(r.choice(len(terms),size=min(192,len(terms)),replace=False))
    anchors=[terms[i] for i in ids]
    basis=enc.encode(anchors)
    kc=kernel((cur@basis.T).toarray()).astype(np.float64)
    kp=kernel((prev@basis.T).toarray()).astype(np.float64)
    wc=weight[:,None]*kc
    wp=weight[:,None]*kp
    gram=kc.T@wc+kp.T@wp
    gram.flat[::len(anchors)+1]+=.04
    rhs=(y.T@(wc+wp)).T
    pred=np.linalg.solve(gram,rhs)
    relerr=np.linalg.norm(gram@pred-rhs)/max(np.linalg.norm(rhs),1e-12)
    assert relerr<1e-9
    return anchors,np.ascontiguousarray(pred,dtype=np.float32),float(relerr)

class Device:
    def __init__(self):
        import torch
        self.t=torch
        self.cuda=torch.cuda.is_available()
        self.calls=0
        if self.cuda:
            torch.cuda.set_per_process_memory_fraction(min(1,32*(1<<30)/torch.cuda.get_device_properties(0).total_memory))
            torch.backends.cuda.matmul.allow_tf32=False
            assert float((torch.ones((1,1),device="cuda")@torch.ones((1,1),device="cuda")).item())==1
    def bind(self,m):
        return self.t.as_tensor(m,device="cuda") if self.cuda else m
    def directional(self,k,m):
        self.calls+=1
        if self.cuda:
            x=(self.t.as_tensor(k,device="cuda")@m).cpu().numpy()
        else:x=k@m
        return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-9)
    def report(self):
        return {"hardware":self.t.cuda.get_device_name() if self.cuda else "CPU","calls":self.calls,
                "peak_cuda_bytes":self.t.cuda.max_memory_allocated() if self.cuda else 0,"torch":str(self.t.__version__)}

def prepare(d,e):
    cur=[p[0] for p in d["queries"]]
    prev=[p[1] for p in d["queries"]]
    joint=[a+" "+b for a,b in zip(cur,prev,strict=True)]
    node=[a+" "+b for a,b in zip(d["bodies"],d["headings"],strict=True)]
    qs=[e.encode(v) for v in (cur,prev,joint)]
    ns=[e.encode(v) for v in (d["bodies"],d["headings"],node)]
    pairing=((0,0),(0,1),(1,0),(1,1),(2,2))
    lex=[(qs[i]@ns[j].T).toarray() for i,j in pairing]
    rc=np.array([e.rarity(v) for v in cur])
    rp=np.array([e.rarity(v) for v in prev])
    return qs,ns,lex,z(bm25(node,joint)),rc,rp
def local(a,b,c,d,w):
    return w*geo(a,d)+(1-w)*geo(b,c)
def feature_set(pre,basis,m,rt):
    qs,ns,lex,lexical,rc,rp=pre
    vectors=[rt.directional(kernel((q@basis.T).toarray()),m) for q in qs]
    pairing=((0,0),(0,1),(1,0),(1,1),(2,2))
    vals=[.5*l+.5*np.maximum(0,(ns[j]@vectors[i].T).T) for l,(i,j) in zip(lex,pairing,strict=True)]
    a,b,c,d,pool=vals
    w=expit(np.log(2.)+3*(rc-rp))[:,None]
    r2=local(a,b,c,d,w)
    wrongw=expit(np.log(2.)+3*(rc-np.roll(rp,1)))[:,None]
    extra={"r2":r2,"pool":pool,"maxsim":w*np.maximum(a,b)+(1-w)*np.maximum(c,d),
           "reuse":geo(np.maximum(a,b),np.maximum(c,d)),"neutral":local(a,b,c,d,.5),
           "wrong_history":local(a,b,np.roll(c,1,axis=0),np.roll(d,1,axis=0),wrongw),
           "same_body":local(a,a,c,c,w)}
    return (np.stack([lexical,z(a),z(b),z(c),z(d)],axis=-1),
            {k:bnd(v)[:,:,None] for k,v in extra.items()},
            np.stack([bnd(geo(a,c)),bnd(geo(a,d)),bnd(geo(b,c)),bnd(geo(b,d))],axis=-1))

def labels_for(gold,n):
    y=np.zeros((len(gold),n),dtype=np.float64)
    for i,g in enumerate(gold):y[i,g]=1/len(g)
    return y
def f_and_g(c,features,bases,labels,center,penalty):
    c=np.asarray(c,dtype=np.float64)
    loss=0.
    derivative=np.zeros_like(c)
    for f,b,y in zip(features,bases,labels,strict=True):
        s=b+f@c
        loss+=(logsumexp(s,axis=1)-(s*y).sum(axis=1)).mean()
        delta=softmax(s,axis=1)-y
        derivative+=np.einsum("qn,qnk->k",delta,f,optimize=False)/len(y)
    diff=c-center
    return loss/len(features)+penalty*(diff@diff),derivative/len(features)+2*penalty*diff
def solve(features,bases,y,center,penalty):
    center=np.asarray(center,dtype=np.float64)
    feats=[np.asarray(f,dtype=np.float64) for f in features]
    result=minimize(f_and_g,center,args=(feats,bases,y,center,penalty),method="L-BFGS-B",jac=True,
                    bounds=[(0,3)]*len(center),options={"ftol":1e-13,"gtol":2e-8,"maxiter":300})
    value,grad=f_and_g(result.x,feats,bases,y,center,penalty)
    projected=result.x-np.clip(result.x-grad,0,3)
    err=float(np.abs(projected).max())
    assert result.success and err<.0002,(result.message,err)
    return result.x,{"loss":float(value),"projected_gradient":err,"iterations":int(result.nit)}
def fit_readout(feats,labels):
    ys=[labels_for(y["gold"],v[0].shape[1]) for v,y in zip(feats,labels,strict=True)]
    basef=[v[0] for v in feats]
    beta,check=solve(basef,[np.zeros(f.shape[:2]) for f in basef],ys,[1,.5,.5,.5,.5],.025)
    bases=[f@beta for f in basef]
    fits,checks={},{"base":check}
    for a in ("r2","pool","maxsim","reuse","general"):
        fs=[v[2] if a=="general" else v[1][a] for v in feats]
        x,c=solve(fs,bases,ys,[0.]*fs[0].shape[-1],.005)
        fits[a]=x.tolist()
        checks[a]=c
    return {"beta":beta.tolist(),"residuals":fits,"checks":checks}
def scores(f,p):
    base=f[0]@p["beta"]
    co=p["residuals"]
    s={"base":base,"bm25":f[0][:,:,0],"general":base+f[2]@co["general"]}
    for a,v in f[1].items():
        s[a]=base+v@co[a if a in co else "r2"]
    return s
