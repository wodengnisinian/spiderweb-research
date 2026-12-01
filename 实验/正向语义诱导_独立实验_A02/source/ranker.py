"""Text-only A02 retrieval on independently compiled natural documents."""
import hashlib
import math
import re
from collections import Counter
import numpy as np

SEEDS=(61,173,269,389,487)
ARMS=("pool","uniform_multi","weighted","r2","lex_only_r2")
STOP=set("a an and are as at be been by for from had has have he her his i in is it its of on or our she that the their these they this those to was we were which who with would you your".split())
def tok(s):
    return [w for w in re.findall(r"[a-z][a-z0-9_-]*",s.lower()) if len(w)>1 and w not in STOP]
def unit(v):
    return v/max(1.e-12,float(np.linalg.norm(v)))
def fit_language(docs):
    freq=Counter();n_sections=0
    for d in docs:
        for card in d["cards"]: freq.update(set(tok(card)));n_sections+=1
    terms=sorted((w for w,c in freq.items() if c>=2),key=lambda w:(-freq[w],w))[:8000]
    vi={w:i for i,w in enumerate(terms)}
    rng=np.random.default_rng(197341)
    basis=rng.choice(np.array([-1.,1.],dtype=np.float32),(len(terms),32))/math.sqrt(32)
    contexts=np.zeros_like(basis)
    for doc in docs:
        for text in doc["cards"]+doc["questions"]:
            ids=np.asarray([vi[w] for w in tok(text) if w in vi],dtype=int)
            for shift in (1,2,3):
                if len(ids)<=shift: continue
                np.add.at(contexts,ids[shift:],basis[ids[:-shift]]/shift)
                np.add.at(contexts,ids[:-shift],basis[ids[shift:]]/shift)
    contexts/=np.maximum(1.e-8,np.linalg.norm(contexts,axis=1,keepdims=True))
    contexts-=contexts.mean(axis=0)
    contexts/=np.maximum(1.e-8,np.linalg.norm(contexts,axis=1,keepdims=True))
    return dict(freq),n_sections,terms,contexts
def features(doc,language):
    freq,num,terms,ctx=language
    vi=terms if isinstance(terms,dict) else {w:i for i,w in enumerate(terms)}
    def idf(w): return math.log1p((num+.5)/(freq.get(w,0)+.5))
    def dense(seq):
        ids=[vi[w] for w in seq if w in vi]
        if not ids: return np.zeros(ctx.shape[1])
        weights=np.asarray([idf(w) for w in seq if w in vi])
        return unit(weights @ ctx[ids])
    def prepare_card(s):
        a=tok(s); cnt=Counter(a)
        weighted={w:c*idf(w) for w,c in cnt.items()}
        norm=math.sqrt(sum(v*v for v in weighted.values())) or 1
        lex={w:v/norm for w,v in weighted.items()}
        chunks=[a[start:start+32] for start in range(0,max(1,len(a)-8),24)]
        return cnt,lex,dense(a),[(set(ch),set(zip(ch,ch[1:])),dense(ch)) for ch in chunks]
    cards=[prepare_card(s) for s in doc["cards"]]; n=len(cards)
    lens=np.array([sum(c[0].values()) for c in cards]);avg=lens.mean()
    winsets=[]; bigsets=[]; wvec=[]; cuts=[]
    for card in cards:
        cuts.append(len(wvec))
        for ws,bs,v in card[3]: winsets.append(ws);bigsets.append(bs);wvec.append(v)
    wvec=np.array(wvec); cardvec=np.array([c[2] for c in cards])
    starts=np.array(cuts); number=np.diff(np.r_[starts,len(wvec)])
    output=[]
    for question in doc["questions"]:
        tokens=tok(question); qt=Counter(tokens)
        bm=np.zeros(n)
        for w,ct in qt.items():
            t=np.array([c[0][w] for c in cards]); df=np.count_nonzero(t)
            bm+=ct*math.log1p((n-df+.5)/(df+.5))*2.2*t/(t+1.2*(.25+.75*lens/avg))
        z=(bm-bm.mean())/max(1.e-6,bm.std())
        size=max(8,math.ceil(len(tokens)/12))
        pieces=[tokens[k:k+size] for k in range(0,len(tokens),size)]
        qfeatures=[];loc=[];pooled=[];lexloc=[]
        for piece in pieces:
            c=Counter(piece); ws=set(c);idf_map={w:idf(w) for w in ws}
            mass=sum(idf_map.values()) or 1
            qvector=dense(piece);ids=np.array([idf_map[w] for w in piece])
            qfeatures.append([min(len(piece),20)/10-1,math.tanh((ids.mean()-4)/3),math.tanh((ids.max()-5)/3),
                              sum(w not in vi for w in piece)/len(piece),sum(qt[w]>1 for w in piece)/len(piece)])
            pairs=set(zip(piece,piece[1:]));pairden=max(1,len(pairs))
            cover=np.fromiter((sum(idf_map[w] for w in ws.intersection(b))/mass for b in winsets),float,count=len(winsets))
            bi=np.fromiter((len(pairs.intersection(b))/pairden for b in bigsets),float,count=len(bigsets))
            lexical=3*cover+bi
            sims=lexical+2*(wvec @ qvector)
            # Bounds on fixed kernels make the positive exponential numerically safe.
            loc.append(.5*np.log(np.add.reduceat(np.exp(2*sims),starts)/number))
            lexloc.append(.5*np.log(np.add.reduceat(np.exp(2*lexical),starts)/number))
            vals={w:v*idf_map[w] for w,v in c.items()}
            norm=math.sqrt(sum(v*v for v in vals.values())) or 1.
            whole=np.array([sum(v*word.get(w,0.) for w,v in vals.items())/norm for _,word,_,_ in cards])
            pooled.append(3*whole+2*(cardvec @ qvector))
        output.append((np.asarray(qfeatures),np.asarray(loc),np.asarray(pooled),np.asarray(lexloc),z,bm))
    return output
def sm(x,axis=0):
    e=np.exp(x-np.max(x,axis=axis,keepdims=True))
    return e/e.sum(axis=axis,keepdims=True)
def softplus(x): return np.logaddexp(0,x)
def one(p,ex,arm,intervention="",gold=None):
    f,local,glob,lex,bm,_=ex; a=p[2:7];g=p[7:12]
    u=np.tanh(f @ a); gate=f @ g;gt=np.tanh(gate)
    raw=glob if arm=="pool" else lex if arm=="lex_only_r2" else local
    response=raw*(1+.2*u+.15*gt)[:,None]
    alpha=sm(gate)
    if arm=="uniform_multi" or intervention=="uniform":alpha=np.full_like(alpha,1/len(alpha))
    if intervention=="swap":alpha=np.roll(alpha,1)
    conj=arm in ("r2","lex_only_r2")
    if conj:
        terms=np.log(alpha[:,None])-response
        mix=sm(terms,0)
        aggregate=-np.logaddexp.reduce(terms,axis=0)
    else:
        mix=alpha[:,None];aggregate=(mix*response).sum(axis=0)
    weight=softplus(p[:2]);score=weight[0]*bm+weight[1]*aggregate
    if gold is None:return score
    probs=sm(score);cost=-math.log(max(1e-300,probs[gold]))
    grad=probs.copy();grad[gold]-=1
    gate_grad=np.zeros(len(f))
    ds=weight[1]*grad
    if conj: gate_grad=np.sum(ds*(alpha[:,None]-mix),axis=1)
    elif arm!="uniform_multi":gate_grad=np.sum(ds*alpha[:,None]*(response-aggregate),axis=1)
    scale=np.sum(ds*mix*raw,axis=1)
    sigmoid=1/(1+np.exp(-p[:2]))
    dp=np.r_[sigmoid*np.array([grad @ bm,grad @ aggregate]), f.T @ (.2*(1-u*u)*scale),
             f.T @ (gate_grad+.15*(1-gt*gt)*scale)]
    return cost,dp
def train(exs,labels,arm,seed):
    init=np.random.default_rng(seed)
    p=init.normal(0,.09,12); p[:2]+=1
    rng=np.random.default_rng(seed+69331)
    m=np.zeros_like(p);v=np.zeros_like(p);t=0; losses=[]
    for epoch in range(16):
        order=rng.permutation(len(exs)); epoch_loss=[]
        for i in range(0,len(order),8):
            ids=order[i:i+8];t+=1
            grad=np.zeros_like(p)
            for d in ids:
                part=[one(p,x,arm,gold=y) for x,y in zip(exs[d],labels[d])]
                grad+=np.mean([g for _,g in part],axis=0)/len(ids)
                epoch_loss.append(float(np.mean([c for c,_ in part])))
            m=.9*m+.1*grad;v=.999*v+.001*grad*grad
            p-=.02*(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1.e-8)
        assert np.isfinite(p).all()
        losses.append(float(np.mean(epoch_loss)))
    return p,losses
def check():
    rng=np.random.default_rng(2357); ex=(rng.normal(size=(3,5)),*(rng.normal(size=(3,9)) for _ in range(3)),rng.normal(size=9),rng.normal(size=9))
    result={}
    for arm in ARMS:
        p=rng.normal(0,.3,12); yy=4; _,g=one(p,ex,arm,gold=yy); errors=[]
        for i in range(len(p)):
            p[i]+=1e-5;l=one(p,ex,arm,gold=yy)[0];p[i]-=2e-5;r=one(p,ex,arm,gold=yy)[0];p[i]+=1e-5
            errors.append(abs((l-r)/2e-5-g[i]))
        result[arm]=max(errors)
        assert result[arm]<1e-6
    return result
