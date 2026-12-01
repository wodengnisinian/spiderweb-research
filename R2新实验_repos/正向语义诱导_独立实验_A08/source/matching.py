import itertools
import math
from collections import Counter
import numpy as np
from scipy import sparse
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize as l2
from io_tools import FIT_ARMS, normalize, tokens

ASSIGN=np.array(list(itertools.permutations(range(4),3)))
def unit(a):
    return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-8)
def standard(a):
    std=a.std(axis=1,keepdims=True)
    return (a-a.mean(axis=1,keepdims=True))/np.where(std>1e-8,std,1)
def bounded(a):
    return np.clip(standard(a),-3,3)/3

def vectorizer(vocab=None):
    return CountVectorizer(ngram_range=(1,2),max_features=7000,vocabulary=vocab,lowercase=False,
                           token_pattern=r"(?u)\b[a-z0-9]+\b",dtype=np.int32)

class Text:
    def __init__(self,words,idf):
        self.cv=vectorizer({w:i for i,w in enumerate(words)})
        self.mass={w:float(s) for w,s in zip(words,idf,strict=True)}
        self.idf=idf
        self.unknown=float(max(idf))

    @classmethod
    def from_bank(cls,bank):
        seq=[normalize(t) for d,l in bank for t in d["nodes"]+d["queries"]]
        cv=vectorizer()
        mat=cv.fit_transform(seq)
        words=cv.get_feature_names_out().tolist()
        df=np.asarray((mat>0).sum(axis=0)).ravel()
        idf=(1+np.log((1+len(seq))/(1+df))).astype(np.float32)
        return cls(words,idf),words

    def encode(self,seq):
        x=self.cv.transform(seq).astype(np.float32)
        x.data=(1+np.log(x.data))*self.idf[x.indices]
        return l2(x,copy=False).tocsr()

    def facets(self,w):
        first=min(3,len(w)-2)
        rest=w[first:]
        masses=np.array([self.mass.get(v,self.unknown) for v in rest])
        cut=1+int(np.argmin(abs(np.cumsum(masses)[:-1]-masses.sum()/2)))
        return [" ".join(w[:first])," ".join(rest[:cut])," ".join(rest[cut:])]

    def paper(self,nodes,queries):
        nodewords=[tokens(t) for t in nodes]
        qwords=[tokens(t) for t in queries]
        nw=[" ".join(w) for w in nodewords]
        qw=[" ".join(w) for w in qwords]
        pieces=[]
        for w in nodewords:
            cuts=[(i*len(w))//4 for i in range(5)]
            pieces.extend(" ".join(w[cuts[i]:cuts[i+1]]) for i in range(4))
        facets=[v for w in qwords for v in self.facets(w)]
        p,q,p4,q3=self.encode(nw),self.encode(qw),self.encode(pieces),self.encode(facets)
        lex=(q3@p4.T).toarray().reshape(len(qw),3,len(nw),4)
        full=(q@p.T).toarray()
        return (p,q,p4,q3,lex,full,standard(bm25(nodewords,qwords)))

def bm25(nodes,queries):
    bags=[Counter(v) for v in nodes]
    size=len(nodes)
    df=Counter(v for bag in bags for v in bag)
    length=np.array([len(w) for w in nodes])
    k=1.2*(.25+.75*length/max(1,length.mean()))
    out=[]
    for q in queries:
        s=np.zeros(size)
        for v,kq in Counter(q).items():
            if df[v]:
                tf=np.array([b[v] for b in bags])
                s+=math.log1p((size-df[v]+.5)/(df[v]+.5))*kq*2.2*tf/(k+tf)
        out.append(s)
    return np.stack(out)

def paired_bank(bank,t):
    qlist,dlist=[],[]
    for paper,lab in bank:
        p=t.encode([normalize(v) for v in paper["nodes"]])
        q=t.encode([normalize(v) for v in paper["queries"]])
        allsum=np.asarray(p.sum(axis=0)).ravel()
        for j,g in enumerate(lab["gold"]):
            pos=np.asarray(p[g].sum(axis=0)).ravel()
            diff=pos/len(g)-(allsum-pos)/(p.shape[0]-len(g))
            qlist.append(q[j])
            dlist.append(sparse.csr_matrix(diff/len(lab["gold"])))
    return sparse.vstack(qlist).tocsr(),sparse.vstack(dlist).tocsr()

def projections(q,d,seed):
    dim=d.shape[1]
    rank=min(40,dim,q.shape[0])
    k=min(rank+12,dim,q.shape[0])
    rng=np.random.default_rng(seed)
    omega=rng.standard_normal((dim,k),dtype=np.float32)
    def forward(v):
        return q.T@(d@v)
    def reverse(v):
        return d.T@(q@v)
    u=np.linalg.qr(forward(omega),mode="reduced")[0]
    v=np.linalg.qr(reverse(u),mode="reduced")[0]
    u=np.linalg.qr(forward(v),mode="reduced")[0]
    small=reverse(u).T
    left,s,right=np.linalg.svd(small,full_matrices=False)
    scale=np.sqrt(np.maximum(0,s[:rank]))
    return (np.ascontiguousarray((u@left[:,:rank])*scale,dtype=np.float32),
            np.ascontiguousarray(right[:rank].T*scale,dtype=np.float32),s[:rank])

class Runtime:
    def __init__(self):
        import torch
        self.t=torch
        self.gpu=torch.cuda.is_available()
        self.calls=0
        self.name="CPU"
        if self.gpu:
            self.name=torch.cuda.get_device_name()
            torch.cuda.set_per_process_memory_fraction(min(1,32*(1<<30)/torch.cuda.get_device_properties(0).total_memory))
            torch.backends.cuda.matmul.allow_tf32=False
            a=torch.eye(2,device="cuda").to_sparse_csr()
            assert torch.allclose(torch.sparse.mm(a,torch.eye(2,device="cuda")),torch.eye(2,device="cuda"))

    def bind(self,w):
        return self.t.as_tensor(w,device="cuda") if self.gpu else w

    def project(self,x,w):
        self.calls+=1
        if not self.gpu:
            return unit(x@w)
        t=self.t
        x=x.sorted_indices()
        s=t.sparse_csr_tensor(t.as_tensor(x.indptr,device="cuda"),t.as_tensor(x.indices,device="cuda"),
                t.as_tensor(x.data,device="cuda"),size=x.shape,device="cuda")
        return unit(t.sparse.mm(s,w).cpu().numpy())

    def status(self):
        return {"device":self.name,"calls":self.calls,"torch":str(self.t.__version__),
                "peak_cuda_allocated":self.t.cuda.max_memory_allocated() if self.gpu else 0}

def allocations(u):
    tau=8.
    matched=sum(u[:,f,:,:][:,:,ASSIGN[:,f]] for f in range(3))/3
    constrained=(logsumexp(tau*matched,axis=2)-np.log(len(ASSIGN)))/tau
    free=(logsumexp((tau/3)*u,axis=3)-np.log(4)).sum(axis=1)/tau
    return constrained,free,u.max(axis=3).mean(axis=1),matched.max(axis=2)

def features(doc,rt,wq,wd):
    p,q,p4,q3,lex,full,bm=doc
    qsem,psem=rt.project(q,wq),rt.project(p,wd)
    sem=np.clip(qsem@psem.T,-1,1)
    frag=rt.project(q3,wq)@rt.project(p4,wd).T
    frag=.5*lex+.5*np.maximum(0,frag.reshape(lex.shape))
    constrained,free,maxsim,hard=allocations(frag)
    lexscore=allocations(lex)[0]
    local={"r2":constrained,"free":free,"maxsim":maxsim,"hard":hard,
           "pool":.5*full+.5*np.maximum(sem,0),"lex":lexscore}
    return bm,standard(sem),{k:bounded(v.astype(np.float64)) for k,v in local.items()}

def target(golds,n):
    y=np.zeros((len(golds),n))
    for i,g in enumerate(golds):
        y[i,g]=1/len(g)
    return y

def loss(s,y):
    return (logsumexp(s,axis=1)-(s*y).sum(axis=1)).mean()

def readouts(batch,labels):
    yy=[target(l["gold"],len(b[0][0])) for b,l in zip(batch,labels,strict=True)]
    def base_loss(beta):
        return np.mean([loss(beta[0]*b+beta[1]*s,y) for (b,s,_),y in zip(batch,yy,strict=True)])+.01*np.sum((beta-1)**2)
    result=minimize(base_loss,[1.,1.],bounds=[(0,3),(0,3)],method="L-BFGS-B",options={"ftol":1e-11})
    assert result.success,result.message
    beta=result.x
    bases=[beta[0]*b+beta[1]*s for b,s,_ in batch]
    coefs={}
    for name in FIT_ARMS:
        def objective(k):
            return np.mean([loss(base+k*v[2][name],y) for base,v,y in zip(bases,batch,yy,strict=True)])+.005*k*k
        result=minimize_scalar(objective,bounds=(0,3),method="bounded",options={"xatol":1.0e-5})
        assert result.success
        coefs[name]=float(min([0.,float(result.x),3.],key=objective))
    return {"beta":beta.tolist(),"lambda":coefs}

def rank_scores(feat,params):
    b,s,local=feat
    beta,k=params["beta"],params["lambda"]
    base=beta[0]*b+beta[1]*s
    scores={"base":base,"bm25":b}
    scores.update({a:base+k[a]*local[a] for a in FIT_ARMS})
    scores["same_free"]=base+k["r2"]*local["free"]
    scores["same_lex"]=base+k["r2"]*local["lex"]
    scores["same_donor"]=base+k["r2"]*np.roll(local["r2"],1,axis=0)
    return scores
