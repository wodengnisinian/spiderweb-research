from collections import Counter,defaultdict
import itertools
import math
import warnings
import numpy as np
from scipy import sparse
from scipy.special import expit,logsumexp
from scipy.stats import rankdata
from sklearn.feature_extraction.text import CountVectorizer,HashingVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize
from text_units import digest,plain,tokens,windows

def counts(vocab=None):
    return CountVectorizer(vocabulary=vocab,ngram_range=(1,2),max_features=16000,min_df=2,
                 token_pattern=r"(?u)\b\w+\b|[%±≤≥]",dtype=np.int32)
class Encoder:
    def __init__(self,vocabulary,idf):
        self.cv=counts({w:i for i,w in enumerate(vocabulary)})
        self.idf=idf
        self.chars=HashingVectorizer(analyzer="char_wb",ngram_range=(3,4),n_features=16384,
                     dtype=np.float32,norm="l2",alternate_sign=False)
    @classmethod
    def fit(cls,bank):
        alltexts=(t for d,l in bank for t in itertools.chain(d["nodes"],itertools.chain.from_iterable(d["fields"])))
        cv=counts();x=cv.fit_transform(alltexts)
        df=np.asarray((x>0).sum(axis=0)).ravel()
        idf=(1+np.log((len(x.indptr))/(1+df))).astype(np.float32)
        vocab=cv.get_feature_names_out().tolist()
        return cls(vocab,idf),vocab
    def encode(self,texts):
        x=self.cv.transform(texts).astype(np.float32)
        x.data=(1+np.log(x.data))*self.idf[x.indices]
        return normalize(x,copy=False).tocsr()
    def query(self,seq):return self.encode(seq),self.chars.transform(seq)

def kernel(q,basis):
    word=(q[0]@basis[0].T).toarray()
    char=(q[1]@basis[1].T).toarray()
    k=.5*(word+char)
    return .5*(k+k*k)

def padded_windows(nodes):
    result=[]
    for node in nodes:
        pieces=windows(node)
        result.extend(pieces if len(pieces)==3 else pieces*3)
    return result

def training_arrays(bank,enc):
    ys,weight,names=[],[],[]
    alltexts,classes,sample_weights=[],[],[]
    for d,l in bank:
        nodes=d["nodes"];x=enc.encode(nodes)
        allsum=np.asarray(x.sum(axis=0)).ravel()
        gold=[set(v) for v in l["gold"]]
        same=defaultdict(list)
        for i,j,t in l["pairs"]:
            if t in ("overlap","disjoint"):
                same[i].append(j);same[j].append(i)
        known={}
        def mu(ids):
            k=tuple(sorted(ids))
            if k not in known:known[k]=np.asarray(x[list(k)].mean(axis=0)).ravel()
            return known[k]
        for i,g in enumerate(gold):
            pos=mu(g)
            base=(pos-(allsum-len(g)*pos)/max(1,len(nodes)-len(g)))
            contrasts=[mu(g-gold[j])-mu(gold[j]-g) for j in same[i]]
            vec=.35*base+.65*np.mean(contrasts,axis=0) if contrasts else base
            ys.append(sparse.csr_matrix(vec));weight.append(1/len(gold));names.append(d["fields"][i][2])
        win=padded_windows(nodes)
        positives={3*j+k for record in l["windows"] for j,kk in record for k in kk}
        # Deduplicate equivalent repeated slots inside a single-window node before sampling.
        representative={};valid=[]
        for i,t in enumerate(win):
            identity=(i//3,t)
            if identity not in representative:representative[identity]=i;valid.append(i)
        positives={representative[(i//3,win[i])] for i in positives}
        queryterms={w for q in d["fields"] for w in tokens(q[2]) if len(w)>=3}
        order=lambda i:digest("A10-report/"+d["id"]+"/"+str(i))
        posids=sorted(positives,key=order)[:64]
        unlocalized={j for record in l["windows"] for j,kk in record if not kk}
        negative=[i for i in valid if i not in positives and i//3 not in unlocalized]
        if not posids or not negative:continue
        hard=sorted(negative,key=lambda i:(-len(set(win[i].split())&queryterms),order(i)))[:len(posids)]
        already=set(hard)
        random=sorted((i for i in negative if i not in already),key=order)[:len(posids)]
        negids=hard+random
        alltexts.extend(win[i] for i in posids+negids)
        classes.extend([1]*len(posids)+[0]*len(negids))
        sample_weights.extend([8/len(posids)]*len(posids)+[8/len(negids)]*len(negids))
    xx=enc.encode(alltexts)
    lr=LogisticRegression(C=3,solver="liblinear",random_state=19837,max_iter=250)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        lr.fit(xx,np.asarray(classes),sample_weight=np.asarray(sample_weights))
    report={"coef":lr.coef_[0].astype(np.float32),"bias":np.asarray(lr.intercept_,dtype=np.float32)}
    diag={"window_samples":len(classes),"positive_windows":int(sum(classes)),"iterations":int(lr.n_iter_[0]),
          "warnings":[str(s.message)[:300] for s in caught]}
    return enc.query(names),sparse.vstack(ys).tocsr(),np.array(weight),sorted({plain(n) for n in names}),report,diag
def train_projection(q,y,weights,terms,enc,seed):
    rng=np.random.default_rng(seed)
    landmarks=[terms[i] for i in np.sort(rng.choice(len(terms),min(len(terms),256),replace=False))]
    k=kernel(q,enc.query(landmarks)).astype(np.float64)
    weighted=k*weights[:,None]
    gram=k.T@weighted
    gram.flat[::len(landmarks)+1]+=.1
    rhs=(y.T@weighted).T
    m=np.linalg.solve(gram,rhs)
    err=np.linalg.norm(gram@m-rhs)/max(1e-12,np.linalg.norm(rhs))
    assert err<1e-9
    return landmarks,np.ascontiguousarray(m,dtype=np.float32),float(err)
class Device:
    def __init__(self,cpu=False):
        self.calls=0;self.gpu=False
        if not cpu:
            import torch
            self.t=torch;self.gpu=torch.cuda.is_available()
            if self.gpu:
                torch.cuda.set_per_process_memory_fraction(min(1,32*(1<<30)/torch.cuda.get_device_properties(0).total_memory))
                torch.backends.cuda.matmul.allow_tf32=False
                assert float((torch.ones((1,1),device="cuda")@torch.ones((1,1),device="cuda")).item())==1
    def bind(self,a):return self.t.as_tensor(a,device="cuda") if self.gpu else a
    def project(self,k,w):
        self.calls+=1
        v=(self.t.as_tensor(k,device="cuda")@w).cpu().numpy() if self.gpu else k@w
        return v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-9)
    def status(self):return {"device":self.t.cuda.get_device_name(0) if self.gpu else "CPU","projection_calls":self.calls,
                              "peak_cuda_allocated":self.t.cuda.max_memory_allocated() if self.gpu else 0}
def bm25(nodes,fields):
    bags=[Counter(tokens(t)) for t in nodes];n=len(bags)
    df=Counter(w for b in bags for w in b)
    lens=np.array([sum(b.values()) for b in bags])
    sat=1.2*(.25+.75*lens/max(1,lens.mean()))
    results=[]
    for a,b,c in fields:
        sc=np.zeros(n)
        for term,k in Counter(tokens(a)+tokens(b)+2*tokens(c)).items():
            if df[term]:
                f=np.array([bag[term] for bag in bags])
                sc+=k*math.log1p((n-df[term]+.5)/(df[term]+.5))*2.2*f/(f+sat)
        results.append(sc)
    return np.stack(results)

def donor_index(fields):
    by=defaultdict(list)
    for i,(a,b,c) in enumerate(fields):by[(plain(a),plain(b))].append(i)
    out=np.arange(len(fields))
    for v in by.values():
        v=sorted(v,key=lambda i:plain(fields[i][2]))
        if len(v)>1:out[v]=v[1:]+v[:1]
    return out

def standard(x):
    x=np.asarray(x,dtype=np.float64);dev=x.std(axis=1,keepdims=True)
    return (x-x.mean(axis=1,keepdims=True))/np.where(dev>1e-9,dev,1)
def bounded(x):return np.clip(standard(x),-3,3)/3
def percentile(x):
    shape=x.shape
    v=np.round(np.asarray(x,dtype=np.float64).reshape(len(x),-1),6)
    rk=rankdata(v,method="average",axis=1)/v.shape[1]
    return np.where(v>0,rk,0).reshape(shape)
def prepare(d,encoder,report):
    fields=d["fields"];bodies=d["nodes"]
    win=padded_windows(bodies)
    x=encoder.encode(bodies);wx=encoder.encode(win)
    aa,bb,cc=map(list,zip(*fields,strict=True))
    current=encoder.query(cc)
    arm=.5*(encoder.encode(aa)+encoder.encode(bb))
    lex=(current[0]@x.T).toarray()
    local=(current[0]@wx.T).toarray()
    arm_full=np.asarray((arm@x.T).toarray())
    arm_w=np.asarray((arm@wx.T).toarray())
    prob=expit(x@report["coef"]+float(report["bias"][0]))
    wprob=expit(wx@report["coef"]+float(report["bias"][0]))
    bcond=wprob[None,:]*(.8+.2*arm_w)
    return {"x":x,"wx":wx,"lex":lex,"local":local,"arms":arm_full,"prob":prob,"b":bcond.reshape(len(fields),len(bodies),3),
            "q":current,"bm":standard(bm25(bodies,fields)),"donor":donor_index(fields)}

def lme(x,axis):return (logsumexp(8*x,axis=axis)-math.log(x.shape[axis]))/8
THRESH=((.30,.20),(.60,.40),(.85,.65))
def channels(a,b,global_a,global_b):
    out=defaultdict(list)
    for t,u in THRESH:
        left=expit((a-t)/.075);right=expit((b-u)/.12)
        aligned=lme(left*right,2)
        pairs=(left[:,:,:,None]*right[:,:,None,:]).reshape(len(a),a.shape[1],9)
        out["r2"].append(aligned)
        out["independent"].append(lme(pairs,2))
        out["maxsim"].append(.5*(left.max(axis=2)+right.max(axis=2)))
        out["local_sum"].append(lme(.5*(left+right),2))
        out["rotate"].append(lme(left*np.roll(right,1,axis=2),2))
        out["pool"].append(expit((global_a-t)/.075)*expit((global_b-u)/.12))
    return {n:np.stack([bounded(v) for v in values],axis=-1) for n,values in out.items()}
def features(p,anchor,w,device):
    v=device.project(kernel(p["q"],anchor),w)
    sem=np.maximum(0,(p["x"]@v.T).T)
    private=np.maximum(0,(p["wx"]@v.T).T)
    raw=.5*(sem+p["lex"])
    aa=percentile((.5*(private+p["local"])).reshape(p["b"].shape))
    whole=percentile(raw)
    bp=p["prob"][None,:]*(.8+.2*p["arms"])
    out=channels(aa,p["b"],whole,bp)
    out["same_independent"]=out["independent"]
    # Keep the original reporting and arm channels even when different spellings have the same normalized arms.
    donor_a=aa[p["donor"]]
    out["donor"]=np.stack([bounded(lme(expit((donor_a-t)/.075)*expit((p["b"]-s)/.12),2))
                           for t,s in THRESH],axis=-1)
    bases=np.stack([p["bm"],standard(p["lex"]),standard(sem),standard(p["arms"]),
                    standard(np.broadcast_to(p["prob"],raw.shape)),standard(whole*bp)],axis=2)
    return bases,out
