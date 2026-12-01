"""Text-only encoders and analytic gradients for the four registered rankers."""
import math
from collections import Counter
import numpy as np

ARMS = ("pool", "uniform_multi", "weighted", "r2")
SEEDS = (101, 211, 307, 401, 503)
HIDDEN = 12

def tokens(text):
    return [clause.split() for clause in text.split("；")]

def fit_vocab(train):
    df = Counter()
    for doc, _ in train:
        df.update({w for text in doc["cards"] + doc["questions"] for clause in tokens(text) for w in clause})
    return {w: i for i, w in enumerate(sorted(w for w, n in df.items() if n >= 5))}

def encode(rows, vocab):
    n, nc = len(rows), len(rows[0][0]["cards"])
    dim = len(vocab)
    max_chunks = max(len(tokens(c)) for doc, _ in rows for c in doc["cards"])
    qarr = np.zeros((n,3,3,dim), dtype=np.float32)
    nodes = np.zeros((n,nc,max_chunks,dim), dtype=np.float32)
    mask = np.zeros((n,nc,max_chunks), dtype=bool)
    lexical = np.zeros((n,3,3,nc,max_chunks), dtype=np.float32)
    def vector(clause, out):
        rare = set()
        for w in clause:
            if w in vocab:
                out[vocab[w]] += 1
            else:
                rare.add(w)
        out /= max(1.0, float(np.linalg.norm(out)))
        return rare
    for a,(doc,_) in enumerate(rows):
        rare_card=[]
        for i,card in enumerate(doc["cards"]):
            parts=tokens(card)
            mask[a,i,:len(parts)] = True
            rare_card.append([vector(part,nodes[a,i,j]) for j,part in enumerate(parts)])
        for b,question in enumerate(doc["questions"]):
            for k,part in enumerate(tokens(question)):
                rare_q = vector(part, qarr[a,b,k])
                for i,card in enumerate(rare_card):
                    lexical[a,b,k,i,:len(card)] = [len(rare_q & r) for r in card]
    return qarr, nodes, mask, lexical

def batch(encoded, ids):
    q,d,mask,x = (a[ids] for a in encoded)
    return (q.reshape(-1,*q.shape[2:]),np.repeat(d,3,axis=0),np.repeat(mask,3,axis=0),
            x.reshape(-1,*x.shape[2:]))

def initial(vsize,seed):
    rng=np.random.default_rng(seed)
    return {"Wq":rng.normal(0,0.40,(vsize,HIDDEN)), "Wd":rng.normal(0,0.40,(vsize,HIDDEN)),
            "gate":rng.normal(0,0.15,HIDDEN), "identity":rng.normal(0,0.15,HIDDEN), "offset":np.array([1.0])}

def softmax(z,axis):
    a=np.exp(z-np.max(z,axis=axis,keepdims=True))
    return a/a.sum(axis=axis,keepdims=True)

def forward(params,inputs,arm,intervention=None,cache=False):
    Q,D,mask,x=inputs
    q=np.tanh(Q @ params["Wq"]); d=np.tanh(D @ params["Wd"])
    b,k,h=q.shape
    n,j=d.shape[1:3]
    d_flat=d.reshape(b,n*j,h)
    sim=(q @ d_flat.swapaxes(1,2)).reshape(b,k,n,j)/math.sqrt(h)
    g=q @ params["gate"]
    a=q @ params["identity"] + params["offset"][0]
    mult=1.8+x*(2.4+g[:,:,None,None])
    local=sim*mult+x*a[:,:,None,None]
    valid=mask[:,None,:,:]
    cnt=valid.sum(axis=-1)
    if arm=="pool":
        local_weights=valid/cnt[:,:,:,None]
        comp=(local*local_weights).sum(axis=-1)
    else:
        masked=np.where(valid,local,-1.e30)
        peak=masked.max(axis=-1,keepdims=True)
        exp=np.exp(masked-peak)
        totals=exp.sum(axis=-1,keepdims=True)
        local_weights=exp/totals
        comp=peak[...,0]+np.log(totals[...,0]/cnt)
    alpha=softmax(g,1)
    if arm=="uniform_multi" or intervention=="uniform":
        alpha=np.full_like(alpha,1/k)
    elif intervention=="swap":
        alpha=np.roll(alpha.reshape(-1,3,k),1,axis=1).reshape(b,k)
    if arm=="r2":
        z=np.log(alpha)[:,:,None]-comp
        peak=z.max(axis=1,keepdims=True)
        shifted=np.exp(z-peak)
        mix=shifted/shifted.sum(axis=1,keepdims=True)
        score=-peak[:,0,:]-np.log(shifted.sum(axis=1))
    else:
        mix=alpha[:,:,None]
        score=np.sum(mix*comp,axis=1)
    if not cache:
        return score
    return score,(q,d_flat,sim,mult,local_weights,comp,alpha,mix)

def loss_grad(params,inputs,gold,arm):
    Q,D,_,x=inputs
    score,(q,dflat,sim,mult,local_weights,comp,alpha,mix)=forward(params,inputs,arm,cache=True)
    b,k,h=q.shape; n,j=D.shape[1:3]
    probs=softmax(score,1)
    loss=-np.log(probs[np.arange(b),gold]).mean()
    gs=probs.copy(); gs[np.arange(b),gold]-=1; gs/=b
    gc=gs[:,None,:]*mix
    if arm=="r2":
        gg=(gs[:,None,:]*(alpha[:,:,None]-mix)).sum(axis=2)
    elif arm=="uniform_multi":
        gg=np.zeros_like(alpha)
    else:
        gg=(gs[:,None,:]*alpha[:,:,None]*(comp-score[:,None,:])).sum(axis=2)
    gl=gc[:,:,:,None]*local_weights
    gi=(gl*x).sum(axis=(2,3)); gg+=(gl*x*sim).sum(axis=(2,3))
    gsim=(gl*mult).reshape(b,k,n*j)/math.sqrt(h)
    gq=gsim @ dflat+gi[:,:,None]*params["identity"]+gg[:,:,None]*params["gate"]
    gd=gsim.swapaxes(1,2) @ q
    d=dflat.reshape(b,n,j,h)
    gWq=Q.reshape(-1,Q.shape[-1]).T @ (gq*(1-q*q)).reshape(-1,h)
    gWd=D.reshape(-1,D.shape[-1]).T @ (gd.reshape(d.shape)*(1-d*d)).reshape(-1,h)
    return float(loss),{"Wq":gWq,"Wd":gWd,"gate":(gg[:,:,None]*q).sum(axis=(0,1)),
                        "identity":(gi[:,:,None]*q).sum(axis=(0,1)),"offset":np.array([gi.sum()])}

def selfcheck():
    rng=np.random.default_rng(17)
    v=7; b=3; k=3; n=4; j=3
    q=rng.normal(size=(b,k,v)); d=rng.normal(size=(b,n,j,v))
    x=rng.integers(0,2,(b,k,n,j)); mask=np.ones((b,n,j),dtype=bool); mask[:,-1,-1]=False
    inputs=(q,d,mask,x); gold=np.array([0,2,1])
    result={}
    for arm in ARMS:
        p=initial(v,123)
        loss,grads=loss_grad(p,inputs,gold,arm)
        worst=0.
        for key,value in p.items():
            for idx in [tuple(0 for _ in value.shape),np.unravel_index(np.abs(grads[key]).argmax(),value.shape)]:
                orig=value[idx]; delta=1.e-5
                value[idx]=orig+delta; lp=loss_grad(p,inputs,gold,arm)[0]
                value[idx]=orig-delta; lm=loss_grad(p,inputs,gold,arm)[0]
                value[idx]=orig
                worst=max(worst,abs((lp-lm)/(2*delta)-grads[key][idx]))
        assert worst<1.e-6, (arm,worst)
        perm=[2,0,3,1]
        np.testing.assert_allclose(forward(p,(q,d[:,perm],mask[:,perm],x[:,:,perm]),arm), forward(p,inputs,arm)[:,perm],atol=1.e-10)
        result[arm]={"max_abs_gradient_error":float(worst),"node_permutation":True}
    # Validate direct factorization of the pooled kernel on one question/node pair, including rare-token x.
    p=initial(v,43)
    rq=rng.integers(0,2,(k,4)); rd=rng.integers(0,2,(j,4))
    qi=np.tanh(q[0] @ p["Wq"]); di=np.tanh(d[0,0] @ p["Wd"])
    gates=qi @ p["gate"]; weights=softmax(gates,0); identity=qi @ p["identity"]+p["offset"][0]
    qf=np.concatenate((1.8*qi/math.sqrt(HIDDEN),((2.4+gates)[:,None,None]*rq[:,:,None]*qi[:,None,:]/math.sqrt(HIDDEN)).reshape(k,-1),rq*identity[:,None]),axis=1)
    df=np.concatenate((di,(rd[:,:,None]*di[:,None,:]).reshape(j,-1),rd),axis=1)
    direct=(weights @ qf) @ df.mean(axis=0)
    expected=forward(p,(q[:1],d[:1,:1],np.ones((1,1,j),bool),(rq @ rd.T)[None,:,None,:]),"pool")[0,0]
    assert abs(direct-expected)<1.e-10
    result["pool_factorization_error"]=abs(float(direct-expected))
    return result

def train(enc,gold,arm,seed):
    p=initial(enc[0].shape[-1],seed)
    m={k:np.zeros_like(v) for k,v in p.items()}; v={k:np.zeros_like(a) for k,a in p.items()}
    rng=np.random.default_rng(seed+70_000)
    history=[]; t=0
    for epoch in range(12):
        losses=[]
        for ids in np.split(rng.permutation(len(gold)),len(gold)//16):
            t+=1
            loss,grads=loss_grad(p,batch(enc,ids),gold[ids].ravel(),arm)
            assert np.isfinite(loss) and all(np.isfinite(a).all() for a in grads.values())
            for k in p:
                m[k]=.9*m[k]+.1*grads[k]; v[k]=.999*v[k]+.001*grads[k]**2
                p[k]-=.008*(m[k]/(1-.9**t))/(np.sqrt(v[k]/(1-.999**t))+1.e-8)
            losses.append(loss)
        history.append(float(np.mean(losses)))
    return p,history

def predict(p,enc,arm,intervention=None):
    num=len(enc[0])
    return np.concatenate([forward(p,batch(enc,np.arange(i,min(i+16,num))),arm,intervention)
                           for i in range(0,num,16)]).reshape(num,3,-1)

def bm25(doc):
    cards=[Counter(c.replace("；"," ").split()) for c in doc["cards"]]
    lens=np.array([sum(c.values()) for c in cards]); n=len(cards); k1=1.2; b=.75
    q=Counter(doc["questions"][0].replace("；"," ").split())
    score=np.zeros(n)
    for w,count in q.items():
        tf=np.array([d[w] for d in cards])
        df=np.count_nonzero(tf)
        idf=math.log1p((n-df+.5)/(df+.5))
        score+=count*idf*tf*(k1+1)/(tf+k1*(1-b+b*lens/lens.mean()))
    return np.tile(score,(3,1))
