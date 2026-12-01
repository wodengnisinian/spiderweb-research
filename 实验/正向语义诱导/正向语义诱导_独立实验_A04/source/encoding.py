"""Visible-text features. The source mask removes the query's own section for every ranker."""
from collections import Counter
import hashlib,math,re
import numpy as np
import torch

PAD_LEN=24; K=4; J=8; OOV=1024; SUBWORD=4096
STOP=set("a an the in of on to at and is are was were he she they it its their his her have has be been those the".split())
def tok(text):return tuple(w for w in re.findall(r"[a-z][a-z'-]*",text.lower()) if len(w)>1 and w not in STOP)
def hid(w):return int.from_bytes(hashlib.blake2b(w.encode(),digest_size=8).digest(),"big")
def vocabulary(docs):
    df=Counter();n=0
    for d in docs:
        for head,body in d["nodes"]:df.update(set(tok(head+" "+body)));n+=1
        for q in d["queries"]:df.update(set(tok(q)));n+=1
    ordered=sorted((t for t,c in df.items() if c>=2),key=lambda s:(-df[s],s))[:16000]
    return {"vocab":{w:i+1 for i,w in enumerate(ordered)},"idf":{w:math.log1p((n+.5)/(c+.5)) for w,c in df.items()},"n":n}
def compress(seq,size):
    if len(seq)<=size:return seq
    return tuple(seq[i] for i in np.linspace(0,len(seq)-1,num=size,dtype=int))
def windows(head,body):
    first=tuple(head[:PAD_LEN]) or tuple(body[:PAD_LEN]);out=[first]
    if len(body)<=PAD_LEN:return out+[tuple(body)]
    count=min(J-1,1+math.ceil((len(body)-PAD_LEN)/PAD_LEN))
    for i in np.linspace(0,len(body)-PAD_LEN,num=count,dtype=int):out.append(tuple(body[i:i+PAD_LEN]))
    return out
def components(words):
    blocks=[]
    for k in range(K):
        a=len(words)*k//K;b=len(words)*(k+1)//K
        blocks.append(compress(words[a:b],PAD_LEN))
    assert all(blocks);return blocks
def pack(doc,lang,device,wordcache):
    vocab=lang["vocab"];idf=lang["idf"];missing=math.log1p((lang["n"]+.5)/.5)
    def code(w):
        if w not in wordcache:
            wid=vocab.get(w) or len(vocab)+1+hid("unk/"+w)%OOV
            wordcache[w]=(wid,1+hid("p/"+w[:4])%SUBWORD,1+hid("s/"+w[-4:])%SUBWORD)
        return wordcache[w]
    n=len(doc["nodes"]);nq=len(doc["queries"])
    node=np.zeros((n,J,PAD_LEN,3),np.int32);mask=np.zeros((n,J),bool);df=Counter();freq=[];lengths=[];post={}
    for i,(title,text) in enumerate(doc["nodes"]):
        body=tok(text);head=tok(title);allw=head+body;c=Counter(allw)
        df.update(c.keys());freq.append(c);lengths.append(len(allw))
        for j,win in enumerate(windows(head,body)):
            if not win:continue
            mask[i,j]=True;node[i,j,:len(win)]=[code(w) for w in win]
            for w in set(win):post.setdefault(w,[]).append((i,j))
    assert mask.any(axis=1).all()
    post={w:tuple(np.asarray(v).T) for w,v in post.items()}
    Q=np.zeros((nq,K,PAD_LEN,3),np.int32);L=np.zeros((nq,K,n,J),np.float32);R=np.zeros((nq,K),np.float32)
    B=np.zeros((nq,n),np.float32);LENS=np.array(lengths,dtype=float);source=np.asarray(doc["source_mask"])
    for y,q in enumerate(doc["queries"]):
        orig=tok(q);pieces=components(orig);eligible=np.arange(n)!=source[y];ne=n-1;av=max(1,LENS[eligible].mean())
        for k,part in enumerate(pieces):
            Q[y,k,:len(part)]=[code(w) for w in part]
            bag=Counter(part);weights={w:ct*idf.get(w,missing) for w,ct in bag.items()};total=sum(weights.values())
            R[y,k]=np.mean([math.log((ne+1)/(1+df[w]-int(w in freq[source[y]]))) for w in part])
            for w,v in weights.items():
                if w in post:L[y,k][post[w]]+=v/total
        for w,ct in Counter(orig).items():
            tf=np.array([c[w] for c in freq]);dd=df[w]-int(tf[source[y]]>0)
            B[y]+=ct*math.log1p((ne-dd+.5)/(dd+.5))*2.2*tf/(tf+1.2*(.25+.75*LENS/av))
        B[y]=(B[y]-B[y,eligible].mean())/max(1.e-6,float(B[y,eligible].std()))
        B[y,source[y]]=0.
    R=(R-R.mean(axis=1,keepdims=True))/np.maximum(R.std(axis=1,keepdims=True),.4)
    def t(x):return torch.from_numpy(x).to(device)
    return {"q":t(Q),"node":t(node),"mask":t(mask),"lex":t(L),"rare":t(R),"bm":t(B),"source":t(source.astype(np.int64))}
