"""End-to-end trainable A04 positive evidence scoring and matched controls."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from encoding import OOV,SUBWORD
ARMS=("pool","maxsim","uniform","additive","r2","lex_only")
SEEDS=(79,193,283,409,521)
METHODS=(*ARMS,"r2_no_pair","r2_swap_dense","bm25")
D=32
def invsoftplus(v):return math.log(math.expm1(v))
def positive_readout(r,alpha,threshold,with_pair=True):
    v=F.softplus(r-threshold[:,:,None]);av=alpha[:,:,None];unary=(av*v).sum(dim=1)
    if not with_pair:return unary
    # Sum unordered products explicitly. Four components keep this inexpensive and cancellation-free.
    pair=torch.zeros_like(unary);norm=torch.zeros_like(alpha[:,0])
    for k in range(alpha.shape[1]):
        for l in range(k):
            joint=2*alpha[:,k]*alpha[:,l]
            pair=pair+joint[:,None]*v[:,k,:]*v[:,l,:];norm=norm+joint
    return unary+.50*pair/norm.clamp_min(1e-6)[:,None]
class Ranker(nn.Module):
    def __init__(self,vocab_size,arm):
        super().__init__();self.arm=arm
        self.word=nn.Embedding(vocab_size+OOV+1,D,padding_idx=0)
        self.sub=nn.Embedding(SUBWORD+1,D,padding_idx=0)
        self.question=nn.Linear(2*D,D);self.node=nn.Linear(2*D,D)
        self.gate=nn.Linear(D,1,bias=False);self.threshold=nn.Linear(D,1,bias=False)
        self.scales=nn.Parameter(torch.tensor([invsoftplus(s) for s in (2.,3.,1.,1.)]))
        nn.init.normal_(self.word.weight,std=.20);nn.init.normal_(self.sub.weight,std=.12)
        with torch.no_grad():self.word.weight[0].zero_();self.sub.weight[0].zero_()
    def segments(self,ids,project):
        wid,p,s=ids.long().unbind(dim=-1)
        vec=self.word(wid)+.4*(self.sub(p)+self.sub(s))
        valid=(wid!=0);n=valid.sum(dim=-1,keepdim=True).clamp_min(1)
        at=torch.arange(wid.shape[-1],device=wid.device)
        left=(at<(n+1)//2)&valid;right=valid&~left
        def mean(sel):return (vec*sel.unsqueeze(-1)).sum(dim=-2)/sel.sum(dim=-1,keepdim=True).clamp_min(1)
        features=torch.cat((mean(valid),mean(left)-mean(right)),dim=-1)
        return F.normalize(torch.tanh(project(features)),dim=-1,eps=1.e-5)
    def forward(self,b,intervention=""):
        q=self.segments(b["q"],self.question);d=self.segments(b["node"],self.node)
        gate=self.gate(q).squeeze(-1);threshold=1.25*torch.tanh(self.threshold(q).squeeze(-1))
        alpha=(gate+.35*b["rare"]).softmax(dim=1)
        if self.arm=="uniform":alpha=torch.ones_like(alpha)/alpha.shape[1]
        simq=q.roll(1,dims=0) if intervention=="swap_dense" else q
        similarities=torch.einsum("qkd,njd->qknj",simq,d)
        s=F.softplus(self.scales)+.0001
        dense=s[0]*(1+.15*gate.tanh())[:,:,None,None]*similarities
        lex=s[1]*(1+.15*threshold.tanh())[:,:,None,None]*b["lex"]
        T=lex if self.arm=="lex_only" else lex+dense
        valid=b["mask"][None,None,:,:];count=b["mask"].sum(dim=1).clamp_min(1)
        if self.arm=="pool":
            avg=(T*valid).sum(dim=-1)/count
            response=(alpha[:,:,None]*avg).sum(dim=1)
        elif self.arm=="maxsim":
            response=(alpha[:,:,None]*T.masked_fill(~valid,-1.e4).amax(dim=-1)).sum(dim=1)
        else:
            r=(torch.logsumexp((2*T).masked_fill(~valid,-1.e4),dim=-1)-count.log())/2
            response=positive_readout(r,alpha,threshold,self.arm!="additive" and intervention!="no_pair")
        result=s[2]*b["bm"]+s[3]*response
        return result.scatter(1,b["source"][:,None],-1.e4)
def objective(scores,gold):
    target=scores.gather(1,gold[:,None]).squeeze(1)
    neg=scores.scatter(1,gold[:,None],-1.e4).amax(dim=1)
    return F.cross_entropy(scores,gold)+.15*F.relu(.35+neg-target).mean()
def checks():
    alpha=torch.tensor([[.12,.21,.39,.28]],dtype=torch.float64)
    t=torch.randn(1,4,3,dtype=torch.float64,requires_grad=True)
    b=torch.zeros(1,4,dtype=torch.float64)
    score=positive_readout(t,alpha,b);gr=torch.autograd.grad(score.sum(),t)[0]
    assert gr.min()>0
    t1=t.detach().clone();t1[0,0,0]+=.0001
    fd=((positive_readout(t1,alpha,b)-score.detach())/.0001)[0,0]
    assert (fd-gr[0,0,0]).abs()<1.e-5
    q=torch.randn(4,12,dtype=torch.float64);n=torch.randn(3,5,12,dtype=torch.float64);T=torch.einsum("kd,njd->knj",q,n)
    direct=alpha @ T.mean(dim=-1);pooled=(alpha @ q) @ n.mean(dim=1).T
    assert torch.allclose(direct,pooled,atol=1.e-10)
    # Equal unary response need not mean equal joint support.
    v=torch.tensor([[[0.,1.],[2.,1.],[0.,1.],[2.,1.]]],dtype=torch.float64)+.05
    raw=torch.log(torch.expm1(v));au=torch.full_like(alpha,.25)
    unary=positive_readout(raw,au,b,False);joint=positive_readout(raw,au,b)
    assert abs(float(unary[0,0]-unary[0,1]))<1.e-10 and joint[0,1]>joint[0,0]
    return {"minimum_local_positive_gradient":float(gr.min()),"finite_difference_error":float(abs(fd-gr[0,0,0])),
            "pooled_factorization_error":float((direct-pooled).abs().max()),"equal_unary_distinguished":True}
