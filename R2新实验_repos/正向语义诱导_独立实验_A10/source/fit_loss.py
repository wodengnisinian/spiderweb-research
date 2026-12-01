"""Equal-study listwise and outcome-switch objectives with analytic derivatives."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logsumexp,softmax
from io_core import FIT

def switches(labels):
    g=[set(v) for v in labels["gold"]]
    return [(i,j,sorted(g[i]-g[j]),sorted(g[j]-g[i])) for i,j,t in labels["pairs"] if t in ("disjoint","overlap")]
def observations(f,b,l):
    f=np.asarray(f,dtype=np.float64);b=np.asarray(b,dtype=np.float64)
    target=np.zeros(b.shape,dtype=np.float64)
    for i,g in enumerate(l["gold"]):target[i,g]=1/len(g)
    active=switches(l)
    fd=[];bd=[]
    for i,j,a,c in active:
        fd.append(.5*(f[i,a].mean(axis=0)-f[i,c].mean(axis=0)+f[j,c].mean(axis=0)-f[j,a].mean(axis=0)))
        bd.append(.5*(b[i,a].mean()-b[i,c].mean()+b[j,c].mean()-b[j,a].mean()))
    return f,b,target,np.asarray(fd,dtype=np.float64).reshape(-1,f.shape[-1]),np.asarray(bd,dtype=np.float64)
def objective(v,rows,center,penalty):
    res=0.;gradient=np.zeros_like(v)
    for f,b,t,ff,bb in rows:
        s=b+f@v
        main=(logsumexp(s,axis=1)-(t*s).sum(axis=1)).mean()
        grad=np.einsum("qn,qnk->k",softmax(s,axis=1)-t,f)/len(t)
        if len(bb):
            m=bb+ff@v
            res+=.7*main+.3*np.logaddexp(0,-m).mean()
            gradient+=.7*grad-.3*(expit(-m)@ff)/len(bb)
        else:
            res+=main;gradient+=grad
    diff=v-center
    return res/len(rows)+penalty*(diff@diff),gradient/len(rows)+2*penalty*diff
def optimize(fs,bs,labels,center,penalty):
    c=np.asarray(center,dtype=np.float64)
    rows=[observations(f,b,l) for f,b,l in zip(fs,bs,labels,strict=True)]
    r=minimize(objective,c,args=(rows,c,penalty),method="L-BFGS-B",jac=True,bounds=[(0,3)]*len(c),
               options={"gtol":1e-8,"ftol":2e-13,"maxiter":300})
    val,g=objective(r.x,rows,c,penalty)
    projected=float(np.max(abs(r.x-np.clip(r.x-g,0,3))))
    assert r.success and projected<.0003,(r.message,projected)
    return r.x,{"projected_gradient":projected,"loss":float(val),"iterations":int(r.nit)}
def fit(feats,labels):
    xs=[f[0] for f in feats]
    beta,diagnostic=optimize(xs,[np.zeros(f.shape[:2]) for f in xs],labels,[1,.5,.5,.5,.5,.5],.02)
    bs=[x@beta for x in xs]
    coefs={};checks={"base":diagnostic}
    for name in FIT:
        w,check=optimize([u[1][name] for u in feats],bs,labels,[0.,0.,0.],.008)
        coefs[name]=w.tolist();checks[name]=check
    return {"beta":beta.tolist(),"residual":coefs,"checks":checks}
def score(features,params):
    base=features[0]@params["beta"]
    out={"base":base,"bm25":features[0][:,:,0]}
    for name,v in features[1].items():
        coef=params["residual"].get(name,params["residual"]["r2"])
        out[name]=base+v@coef
    return out
