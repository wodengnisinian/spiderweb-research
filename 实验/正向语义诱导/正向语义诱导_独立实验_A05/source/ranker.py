"""Bounded, translation-equivariant local co-support and controlled alternatives."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from features import AFFIX, K, WORD

ARMS=("pool","maxsim","uniform","mean","lex_only","r2")
SEEDS=(83,197,311,433,569)
MODES=("no_balance","shift_windows","donor_dense")
METHODS=(*ARMS,"bm25",*("r2_"+s for s in MODES))
D=12

def inverse_softplus(x):
    return math.log(math.expm1(x))

def co_local(h,alpha,mix):
    weights=alpha[:,:,None,None]
    mean=(weights*h).sum(1)
    minimum=-torch.logsumexp(weights.clamp_min(1.e-12).log()-4*h,dim=1)/4
    return mean+mix*(minimum-mean)

def windows_lme(value,mask):
    valid=mask[None,:,:]
    count=mask.sum(-1).clamp_min(1)
    return (torch.logsumexp((8*value).masked_fill(~valid,-1.e4),dim=-1)-count.log())/8

def shift(h,mask):
    q,k,n,w=h.shape
    count=mask.sum(1).clamp_min(1)
    offsets=torch.arange(k,device=h.device)[None,:,None,None]
    j=torch.arange(w,device=h.device)[None,None,None,:]
    index=(j+offsets)%count[None,None,:,None]
    return h.gather(-1,index.expand(q,k,n,w))

class Ranker(nn.Module):
    def __init__(self,arm):
        super().__init__()
        self.arm=arm
        self.word=nn.Embedding(WORD+1,D,padding_idx=0)
        self.affix=nn.Embedding(AFFIX+1,D,padding_idx=0)
        self.shape=nn.Embedding(6,D,padding_idx=0)
        self.query=nn.Linear(2*D,D)
        self.evidence=nn.Linear(D,D)
        self.gate=nn.Linear(D,1,bias=False)
        self.threshold=nn.Linear(D,1)
        self.positive=nn.Parameter(torch.tensor([inverse_softplus(v) for v in (4.,1.2,.9,4.)]))
        self.balance=nn.Parameter(torch.tensor(0.))
        for table in (self.word,self.affix,self.shape):
            nn.init.normal_(table.weight,std=.15)
            with torch.no_grad():
                table.weight[0].zero_()

    def encode(self,ids):
        wid,aff,form=ids.long().unbind(-1)
        x=self.word(wid)+.35*self.affix(aff)+.35*self.shape(form)
        return x.sum(-2)/(wid!=0).sum(-1,keepdim=True).clamp_min(1)

    def forward(self,b,mode="",aux=False):
        parts=self.encode(b["q"])
        whole=parts.mean(1,keepdim=True).expand_as(parts)
        q=F.normalize(torch.tanh(self.query(torch.cat((parts,whole),dim=-1))),dim=-1,eps=1.e-6)
        v=F.normalize(torch.tanh(self.evidence(self.encode(b["x"]))),dim=-1,eps=1.e-6)
        alpha=torch.softmax(self.gate(q).squeeze(-1)+.25*b["rare"],dim=1)
        if self.arm=="uniform":
            alpha=torch.full_like(alpha,1/K)
        dense_q=q.roll(1,dims=0) if mode=="donor_dense" else q
        s=F.softplus(self.positive)+1.e-5
        t=s[0]*(b["lex"]-.3)+self.threshold(q).tanh().squeeze(-1)[:,:,None,None]
        if self.arm!="lex_only":
            t=t+s[1]*torch.einsum("qkd,njd->qknj",dense_q,v)
        valid=b["mask"]
        u=(alpha[:,:,None,None]*t).sum(dim=1)
        h=t.sigmoid()
        if self.arm=="pool":
            # Affine readout preserves the pooled-vector factorization of the dense dot product.
            average=(u*valid[None,:,:]).sum(-1)/valid.sum(-1).clamp_min(1)
            response=.5+.18*average
        elif self.arm=="maxsim":
            response=(alpha[:,:,None]*h.masked_fill(~valid[None,None,:,:],-1.e4).max(-1).values).sum(1)
        else:
            if mode=="shift_windows":
                h=shift(h,valid)
            mix=0. if self.arm=="mean" or mode=="no_balance" else .1+.8*self.balance.sigmoid()
            response=windows_lme(co_local(h,alpha,mix),valid)
        scores=s[2]*b["bm"]+s[3]*response
        return (scores,u) if aux else scores

def objective(net,b,gold,local_target):
    scores,windows=net(b,aux=True)
    row=torch.arange(len(gold),device=gold.device)
    correct=scores[row,gold]
    negatives=scores.scatter(1,gold[:,None],-1.e4).max(1).values
    loc=windows[row,gold]
    valid=b["mask"][gold]
    lognorm=torch.logsumexp(loc.masked_fill(~valid,-1.e4),dim=-1)
    numerator=torch.logsumexp(loc.masked_fill(~local_target,-1.e4),dim=-1)
    return F.cross_entropy(scores,gold)+.15*F.relu(.35+negatives-correct).mean()+.35*(lognorm-numerator).mean()

def numeric_checks():
    h=torch.tensor([[[[.82,.21],[.75,.25]],[[.16,.90],[.70,.10]],[[.80,.20],[.80,.14]]]],
                   dtype=torch.float64,requires_grad=True)
    alpha=torch.tensor([[.2,.3,.5]],dtype=torch.float64)
    c=co_local(h,alpha,.55)
    coeff=torch.autograd.grad(c.sum(),h)[0]
    shifted=co_local(h.detach()+.13,alpha,.55)
    assert (coeff>0).all() and torch.allclose(shifted,c.detach()+.13,atol=1.e-12)
    assert torch.allclose(coeff.sum(1),torch.ones_like(c),atol=1.e-12)
    h2=h.detach().clone()
    h2[0,1,0]=h2[0,1,0].flip(0)
    assert torch.equal(h.detach().amax(-1),h2.amax(-1))
    mask=torch.ones(2,2,dtype=torch.bool)
    diff=float((windows_lme(co_local(h2,alpha,.55),mask)-windows_lme(c.detach(),mask))[0,0])
    assert diff>.001
    shifted_windows=shift(h.detach(),mask)
    assert torch.allclose(h.detach().sort(-1).values,shifted_windows.sort(-1).values)
    eps=1.e-5
    h3=h.detach().clone()
    h3[0,1,0,0]+=eps
    err=float(abs((co_local(h3,alpha,.55)[0,0,0]-c[0,0,0].detach())/eps-coeff[0,1,0,0]))
    assert err < 1.e-4
    return {"min_derivative":float(coeff.min()),"translation_error":float((shifted-c.detach()-.13).abs().max()),
            "equal_marginals_colocation_gap":diff,"finite_difference_error":err}
