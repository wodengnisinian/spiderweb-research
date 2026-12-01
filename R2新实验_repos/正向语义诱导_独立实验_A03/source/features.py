"""A03 text-only kernels, within-document supervision and matched readouts."""
import collections,hashlib,math,re
import numpy as np

SEEDS=(73,191,281,397,509)
ARMS=("pool","uniform_multi","maxsim","marginal","r2","lex_only","scrambled")
METHODS=(*ARMS,"r2_rotate","r2_shuffle","bm25")
TEMPS=(.7,1.3,2.2)
STOP=set("a an and are as at be been by for from had has have he her his i in is it its of on or our she that the their these they this those to was we were which who with would you your what whether how into than will".split())
def words(text):
    return tuple(t for t in re.findall(r"[a-z][a-z0-9'-]*",text.lower()) if len(t)>1 and t not in STOP)
def doc_text(doc):
    return {"id":doc["id"],"day":doc["day"],"q":[words(q) for q in doc["questions"]],"a":[words(a) for a in doc["nodes"]]}
def signature(s):
    return int.from_bytes(hashlib.blake2b(s.encode(),digest_size=8).digest(),"big")
def estimate(ds,labels):
    qfreq=collections.Counter();afreq=collections.Counter();nanswers=0
    for d in ds:
        for q in d["q"]:qfreq.update(set(q))
        for a in d["a"]:afreq.update(set(a));nanswers+=1
    qs=sorted((w for w,v in qfreq.items() if v>=2),key=lambda w:(-qfreq[w],w))[:2800]
    ans=sorted((w for w,v in afreq.items() if v>=2),key=lambda w:(-afreq[w],w))[:3800]
    iq={w:i for i,w in enumerate(qs)};ia={w:i for i,w in enumerate(ans)}
    pairs=[]
    for d,y in zip(ds,labels):
        qa=[np.array(sorted({iq[w] for w in q if w in iq},reverse=True)[:32],int) for q in d["q"]]
        aa=[np.array(sorted({ia[w] for w in a if w in ia},reverse=True)[:48],int) for a in d["a"]]
        offset=1+signature(d["id"]+"/null")%(len(aa)-1)
        pairs.append((qa,aa,y,offset))
    def table(false_pairs):
        pos=np.zeros((len(qs),len(ans)),np.float32);bg=np.zeros_like(pos)
        for qa,aa,ys,offset in pairs:
            n=len(aa)
            for q,g in zip(qa,ys):
                if false_pairs:g=(g+offset)%n
                pos[np.ix_(q,aa[g])]+=1
                for delta in (1,1+n//3,1+(2*n)//3):
                    bg[np.ix_(q,aa[(g+delta)%n])]+=1
        out={}
        for i,w in enumerate(qs):
            ix=np.flatnonzero(pos[i]>=2)
            if not len(ix):continue
            c=pos[i,ix]
            values=np.maximum(0,np.log((c+.75)/(bg[i,ix]/3+.75)))*c/(c+3)
            if w in ia:values[ix==ia[w]]=0
            best=np.argsort(-values,kind="stable")[:12]
            den=2+float(values[best].sum())
            vals=[(ans[ix[k]],float(values[k]/den)) for k in best if values[k]>0]
            if vals:out[w]=vals
        return out
    return {"df":dict(afreq),"n":nanswers,"true":table(False),"null":table(True)}
def softened(t,starts,num,alpha,h,mode):
    if mode=="pool":
        av=np.add.reduceat(t,starts,axis=1)/num
        return alpha @ av
    if mode=="maxsim":return alpha @ np.maximum.reduceat(t,starts,axis=1)
    comp=np.log(np.add.reduceat(np.exp(h*t),starts,axis=1)/num)/h
    marginal=-np.log(alpha @ np.exp(-h*comp))/h
    if mode=="marginal":return marginal
    joint=-np.log(alpha @ np.exp(-h*t))/h
    best_joint=np.log(np.add.reduceat(np.exp(h*joint),starts)/num)/h
    return .5*(best_joint+marginal)
def compute(doc,lang):
    # Only words enter this function's scores. IDs/dates are used elsewhere for fold assignment and reporting.
    nodes=doc["a"];n=len(nodes);df=collections.Counter();counts=[];lens=[];starts=[];post=collections.defaultdict(list);j=0
    for node in nodes:
        count=collections.Counter(node);df.update(count.keys());counts.append(count);lens.append(len(node));starts.append(j)
        windows=[node[i:i+24] for i in range(0,max(1,len(node)-8),16)]
        for win in windows:
            for w in set(win):post[w].append(j)
            j+=1
    for w in post:post[w]=np.asarray(post[w],dtype=int)
    starts=np.array(starts);num=np.diff(np.r_[starts,j]);lens=np.array(lens);mean_len=max(1.,lens.mean())
    def idf(w):return math.log1p((lang["n"]+.5)/(lang["df"].get(w,0)+.5))
    result=[]
    for query in doc["q"]:
        bm=np.zeros(n)
        for w,count in collections.Counter(query).items():
            tf=np.array([a[w] for a in counts]);d=df[w]
            bm+=count*math.log1p((n-d+.5)/(d+.5))*2.2*tf/(tf+1.2*(.25+.75*lens/mean_len))
        z=(bm-bm.mean())/max(1.e-8,float(bm.std()))
        width=max(4,math.ceil(len(query)/8))
        pieces=[query[i:i+width] for i in range(0,len(query),width)]
        lex=np.zeros((len(pieces),j));real=np.zeros_like(lex);null=np.zeros_like(lex)
        rare=[]
        for k,piece in enumerate(pieces):
            cnt=collections.Counter(piece);idfvec={w:idf(w)*v for w,v in cnt.items()};mass=sum(idfvec.values())
            rare.append(np.mean([math.log((n+1)/(1+df[w])) for w in piece]))
            for w,iw in idfvec.items():
                iw/=mass
                if w in post:lex[k,post[w]]+=3*iw
                for target,kind in ((real,"true"),(null,"null")):
                    for v,weight in lang[kind].get(w,()):
                        if v in post:target[k,post[v]]+=2*iw*weight
        response=lex+real;null_response=lex+null
        rarity=np.asarray(rare);rarity=(rarity-rarity.mean())/max(.35,float(rarity.std()))
        moved=response.copy()
        rng=np.random.default_rng(signature("window-intervention/"+" ".join(query)))
        for k in range(len(pieces)):
            for begin,length in zip(starts,num):
                if length>1:
                    moved[k,begin:begin+length]=response[k,begin+rng.permutation(length)]
        feats={m:[z] for m in METHODS if m!="bm25"}
        for h in TEMPS:
            logits=h*rarity;alpha=np.exp(logits-logits.max());alpha/=alpha.sum()
            equal=np.full_like(alpha,1/len(alpha))
            for m in feats:
                if m=="lex_only":t=lex
                elif m=="scrambled":t=null_response
                elif m=="r2_shuffle":t=moved
                else:t=response
                a=equal if m=="uniform_multi" else np.roll(alpha,1) if m=="r2_rotate" else alpha
                feats[m].append(softened(t,starts,num,a,h,m))
        result.append({**{m:np.stack(v,axis=1) for m,v in feats.items()},"bm25":bm})
    return result
def fit_ranker(examples,labels,arm,seed):
    rng=np.random.default_rng(seed); p=rng.normal(.45,.12,4)
    shuf=np.random.default_rng(seed+38211);m=np.zeros_like(p);v=np.zeros_like(p);step=0;losses=[]
    # Keep variable-length candidate groups intact, vectorizing questions within each document.
    packed=[np.stack([q[arm] for q in d]) for d in examples]
    for epoch in range(16):
        order=shuf.permutation(len(packed)); batch_losses=[]
        for b in range(0,len(order),8):
            ids=order[b:b+8];grad=np.zeros(4);step+=1
            positive=np.logaddexp(0,p);link=1/(1+np.exp(-p))
            for i in ids:
                x=packed[i];y=labels[i];score=x @ positive
                probs=np.exp(score-score.max(axis=1,keepdims=True));probs/=probs.sum(axis=1,keepdims=True)
                ix=np.arange(len(y));batch_losses.append(float(-np.log(probs[ix,y]).mean()))
                probs[ix,y]-=1
                grad+=(probs[:,:,None]*x).sum(axis=(0,1))/len(y)
            grad*=link/len(ids);m=.9*m+.1*grad;v=.999*v+.001*grad*grad
            p-=.025*(m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1.e-8)
        assert np.isfinite(p).all();losses.append(float(np.mean(batch_losses)))
    return p,losses
def self_check():
    # A wrong node can dominate both old component marginals despite lacking joint support.
    t=np.array([[1.9,0.,2.,0.],[1.9,0.,0.,2.]])
    starts=np.array([0,2]);num=np.array([2,2]);a=np.array([.5,.5]);h=1.
    marginal=softened(t,starts,num,a,h,"marginal")
    full=softened(t,starts,num,a,h,"r2")
    assert marginal[0]<marginal[1] and full[0]>full[1]
    rng=np.random.default_rng(10111);q=rng.normal(size=(3,8));d=rng.normal(size=(6,8));av=np.array([.2,.5,.3])
    ts=q @ d.T; st=np.array([0,3]);nn=np.array([3,3])
    np.testing.assert_allclose(softened(ts,st,nn,av,1.,"pool"),(av@q) @ d.reshape(2,3,8).mean(axis=1).T)
    for k in range(2):
        for j in range(4):
            elevated=t.copy();elevated[k,j]+=.001
            new=softened(elevated,starts,num,a,h,"r2");assert new[j//2]>full[j//2] and abs(new[1-j//2]-full[1-j//2])<1.e-12
    return {"old_marginal":marginal.tolist(),"new_joint_plus_marginal":full.tolist(),"pool_factorization":True,"positive_response_tests":8}
