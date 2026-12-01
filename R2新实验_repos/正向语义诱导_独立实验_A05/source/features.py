"""Visible article/question features and a separate training-only local label converter."""
from collections import Counter
from functools import lru_cache
import hashlib
import math
import re
import unicodedata
import numpy as np
import torch

K, W, L, WORD, AFFIX = 3, 8, 32, 4096, 512
TOKEN = re.compile(r"[^\W_]+")
STOP = frozenset("the a an and of to for with from as by in at is was were are be been that this these those does do did".split())

def normalize(text):
    return unicodedata.normalize("NFKC",text).casefold()

def prefix(question):
    return " ".join(normalize(m.group()) for m in list(TOKEN.finditer(question))[:4])

def bucket(text, size):
    return 1+int.from_bytes(hashlib.blake2b(text.encode("utf8"),digest_size=8).digest(),"big")%size

@lru_cache(maxsize=120000)
def code(surface):
    word=normalize(surface)
    shape = 1 if surface.isdigit() else 2 if any(x.isdigit() for x in surface) else 3 if surface.isupper() else 4 if surface[0].isupper() else 5
    return (bucket("A05/"+word,WORD),bucket("A05-affix/"+word[-4:],AFFIX),shape)

def ranges(n, parts):
    return [(n*k//parts, n*(k+1)//parts) for k in range(parts)]

def sampled(forms):
    if len(forms)>L:
        forms=[forms[i] for i in np.linspace(0,len(forms)-1,L,dtype=int)]
    result=np.zeros((L,3),dtype=np.int32)
    result[:len(forms)]=[code(s) for s in forms]
    return result

def pack(doc,device):
    paragraphs=doc["paragraphs"]
    queries=doc["queries"]
    n,nq=len(paragraphs),len(queries)
    x=np.zeros((n,W,L,3),dtype=np.int32)
    mask=np.zeros((n,W),dtype=bool)
    all_offsets=[]
    fw=[]
    lengths=[]
    present={}
    df=Counter()
    for i,paragraph in enumerate(paragraphs):
        matches=list(TOKEN.finditer(paragraph))
        forms=[m.group() for m in matches]
        norm=[normalize(w) for w in forms]
        parts=ranges(len(forms),min(W,max(1,math.ceil(len(forms)/24))))
        offsets=[]
        for j,(start,end) in enumerate(parts):
            x[i,j]=sampled(forms[start:end])
            offsets.append((matches[start].start(),matches[end-1].end()))
            mask[i,j]=True
            for w in set(norm[start:end]):
                present.setdefault(w,[]).append((i,j))
        all_offsets.append(offsets)
        count=Counter(norm)
        fw.append(count)
        lengths.append(len(forms))
        df.update(count.keys())
    present={w:tuple(np.asarray(v).T) for w,v in present.items()}
    lengths=np.asarray(lengths,dtype=np.float64)
    length_factor=1.2*(.25+.75*lengths/max(1.,lengths.mean()))
    bm=np.zeros((nq,n),dtype=np.float32)
    lex=np.zeros((nq,K,n,W),dtype=np.float32)
    q=np.zeros((nq,K,L,3),dtype=np.int32)
    rare=np.zeros((nq,K),dtype=np.float32)
    for a,question in enumerate(queries):
        forms=[m.group() for m in TOKEN.finditer(question)]
        assert len(forms)>=K
        words=[normalize(w) for w in forms]
        def idf(w):
            return math.log1p((n-df[w]+.5)/(df[w]+.5))
        for k,(start,end) in enumerate(ranges(len(words),K)):
            q[a,k]=sampled(forms[start:end])
            bag=Counter(words[start:end])
            weights={w:c*idf(w)*(.12 if w in STOP else 1.) for w,c in bag.items()}
            total=sum(weights.values())
            rare[a,k]=total/(end-start)
            for w,weight in weights.items():
                if w in present:
                    lex[a,k][present[w]]+=weight/total
        for w,count in Counter(words).items():
            tf=np.fromiter((p[w] for p in fw),dtype=np.float64,count=n)
            bm[a]+=count*idf(w)*2.2*tf/(tf+length_factor)
        bm[a]=(bm[a]-bm[a].mean())/max(.00001,float(bm[a].std()))
    rare=(rare-rare.mean(axis=1,keepdims=True))/np.maximum(.25,rare.std(axis=1,keepdims=True))
    def t(v):
        return torch.from_numpy(v).to(device)
    return {"q":t(q),"x":t(x),"mask":t(mask),"rare":t(rare),"lex":t(lex),"bm":t(bm),"positions":all_offsets}

def training_targets(b,label):
    gold=label["gold"]
    target=np.zeros((len(gold),W),dtype=bool)
    for q,(i,answers) in enumerate(zip(gold,label["answer_ranges"],strict=True)):
        for a,z in answers:
            overlaps=[max(0,min(z,end)-max(a,start)) for start,end in b["positions"][i]]
            best=max(overlaps)
            assert best>0
            for j,v in enumerate(overlaps):
                if v==best:
                    target[q,j]=True
    return (torch.as_tensor(gold,device=b["bm"].device),
            torch.from_numpy(target).to(b["bm"].device))
