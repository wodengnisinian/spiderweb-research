"""Two latent roles over every sentence. Assignment is supervised only during training."""
from collections import Counter
from functools import lru_cache
import hashlib
import math
import re
import unicodedata
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
ARMS=("pool","maxsim","flat","mixture","noassign","lex_only","r2")
SEEDS=(89,199,313,439,577)
INTERVENTIONS=("collapse","local_sigmoid","donor")
METHODS=(*ARMS,"bm25",*("r2_"+a for a in INTERVENTIONS))
L=36
V=2048
M=512
D=16
def tokens(s):
    return re.findall(r"[^\W_]+",unicodedata.normalize("NFKC",s).casefold())
def opener(q):return " ".join(tokens(q)[:4])
@lru_cache(maxsize=60000)
def token_code(w):
    def ix(s,m):return int.from_bytes(hashlib.blake2b(s.encode("utf8"),digest_size=8).digest(),"big")%m+1
    return ix("a06w/"+w,V),ix("a06m/"+w[-4:],M)
def pack(doc,device):
    ns=len(doc["sentences"]);nq=len(doc["queries"])
    allwords=[tokens(s) for s in doc["sentences"]]
    df=Counter();cts=[]
    for ws in allwords:
        ct=Counter(ws);df.update(ct.keys());cts.append(ct)
    def sampled(ws):
        return ws if len(ws)<=L else [ws[i] for i in np.linspace(0,len(ws)-1,L,dtype=int)]
    ncode=np.zeros((ns,L,2),np.int32);qcode=np.zeros((nq,L,2),np.int32)
    lens=np.array([len(ws) for ws in allwords])
    gf=1.2*(.25+.75*lens/lens.mean())
    for i,ws in enumerate(allwords):
        visible=sampled(ws);ncode[i,:len(visible)]=[token_code(w) for w in visible]
    literal=np.zeros((nq,L,ns),np.float32);rare=np.zeros((nq,L),np.float32);bm=np.zeros((nq,ns),np.float32)
    for j,q in enumerate(doc["queries"]):
        ws=tokens(q);visible=sampled(ws);qcode[j,:len(visible)]=[token_code(w) for w in visible]
        for k,w in enumerate(visible):
            idf=math.log1p((ns-df[w]+.5)/(df[w]+.5))
            rare[j,k]=idf
            literal[j,k]=[float(w in t)*idf for t in cts]
        for w,count in Counter(ws).items():
            tf=np.array([c[w] for c in cts]);idf=math.log1p((ns-df[w]+.5)/(df[w]+.5))
            bm[j]+=count*idf*2.2*tf/(tf+gf)
        bm[j]=(bm[j]-bm[j].mean())/max(1.e-5,float(bm[j].std()))
    def t(v):return torch.from_numpy(v).to(device)
    return {"q":t(qcode),"n":t(ncode),"lex":t(literal),"idf":t(rare),"bm":t(bm)}
def positive_union(p):
    a,b=p.unbind(1)
    return a+b-a*b
def log_union(p):
    return positive_union(p).clamp_min(1.e-10).log()
class Model(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        self.word=nn.Embedding(V+1,D,padding_idx=0)
        self.affix=nn.Embedding(M+1,D,padding_idx=0)
        self.attn=nn.Linear(2*D,2)
        self.qproj=nn.ModuleList([nn.Linear(D,D) for _ in range(2)])
        self.sproj=nn.Linear(D,D)
        self.pos=nn.Parameter(torch.tensor([-1.,1.]))
        self.scale=nn.Parameter(torch.tensor([math.log(math.expm1(v)) for v in (1.,2.,1.)]))
        for table in (self.word,self.affix):
            nn.init.normal_(table.weight,std=.2)
            with torch.no_grad():table.weight[0].zero_()
    def embed(self,code):
        w,a=code.long().unbind(-1)
        return self.word(w)+.4*self.affix(a),w.ne(0)
    def forward(self,b,mode="",training_loss=False):
        q,mask=self.embed(b["q"]);n,nmask=self.embed(b["n"])
        length=mask.sum(1,keepdim=True).clamp_min(1)
        avg=q.sum(1)/length
        pair=torch.cat((q,avg[:,None,:].expand_as(q)),dim=-1)
        pos=2*torch.arange(q.shape[1],device=q.device)[None,:]/(length-1).clamp_min(1)-1
        a=self.attn(pair).transpose(1,2)+self.pos[None,:,None]*pos[:,None,:]+.25*b["idf"][:,None,:]
        if self.arm=="flat":
            a=torch.zeros_like(a)
        alpha=a.masked_fill(~mask[:,None,:],-1.e4).softmax(-1)
        qroles=torch.einsum("qkt,qtd->qkd",alpha,q)
        u=torch.stack([F.normalize(torch.tanh(self.qproj[k](qroles[:,k])),dim=-1) for k in range(2)],dim=1)
        e=F.normalize(torch.tanh(self.sproj(n.sum(1)/nmask.sum(1,keepdim=True).clamp_min(1))),dim=-1)
        scale=F.softplus(self.scale)+1.e-5
        logits=scale[0]*b["bm"][:,None,:]+scale[1]*torch.einsum("qkt,qtn->qkn",alpha,b["lex"])
        if self.arm!="lex_only":
            active=u.roll(1,dims=0) if mode=="donor" else u
            logits=logits+scale[2]*torch.einsum("qkd,nd->qkn",active,e)
        logp=logits.log_softmax(-1);p=logp.exp()
        if self.arm=="pool":score=logits.mean(1)
        elif self.arm=="maxsim":score=logits.amax(1)
        elif self.arm=="mixture":score=p.mean(1).clamp_min(1.e-10).log()
        elif mode=="collapse":score=log_union(p.mean(1,keepdim=True).expand_as(p))
        elif mode=="local_sigmoid":score=log_union(logits.sigmoid())
        else:score=log_union(p)
        return (score,logp) if training_loss else score

def criterion(model,b,target):
    scores,lp=model(b,training_loss=True)
    a,z=target.unbind(1);ix=torch.arange(len(a),device=a.device)
    left=lp[ix,0,a]+lp[ix,1,z];right=lp[ix,0,z]+lp[ix,1,a]
    pair=-.5*(left+right) if model.arm=="noassign" else -torch.logaddexp(left,right)
    margin=-scores.log_softmax(-1).gather(1,target).mean(-1)
    return (.6*pair+.4*margin).mean()

def math_checks():
    p=torch.tensor([[[.65,.32,.03],[.1,.25,.65]]],dtype=torch.float64,requires_grad=True)
    u=positive_union(p)
    grad=torch.autograd.grad(u.sum(),p)[0]
    assert (grad>0).all() and torch.allclose(grad,1-p.detach().flip(1))
    perm=[2,0,1]
    assert torch.allclose(positive_union(p.detach()[:,:,perm]),u.detach()[:,perm])
    g=torch.tensor([[.6,.3,.1],[.2,.1,.7]],dtype=torch.float64)
    correct=-torch.log(g[0,0]*g[1,2]+g[0,2]*g[1,0])
    flipped=-torch.log(g[1,0]*g[0,2]+g[1,2]*g[0,0])
    assert torch.equal(correct,flipped)
    # A degree of overlap that affects both roles changes the top two under union vs arithmetic mixture.
    witness=[[.14,.31,.55],[.675,.31,.015]]
    probe=torch.tensor([witness],dtype=torch.float64)
    assert probe.mean(1)[0].topk(2).indices.tolist()==[0,1]
    assert positive_union(probe)[0].topk(2).indices.tolist()==[0,2]
    return {"minimum_partial_derivative":float(grad.min()),"unsorted_evidence_label_invariant":True,
            "candidate_permutation_equivariant":True,"strict_top_two_separation_example":witness}
