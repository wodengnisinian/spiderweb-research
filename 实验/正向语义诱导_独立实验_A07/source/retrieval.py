import collections
import math
import os
import re
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp, softmax
from sklearn.cluster import KMeans
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

from common import RESIDUAL, ROOT, salted

def unit(x):
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)

def zdoc(x):
    x = np.asarray(x, dtype=np.float64)
    mean = x.mean(axis=-1, keepdims=True)
    std = x.std(axis=-1, keepdims=True)
    return (x-mean) / np.where(std > 1e-8, std, 1)

def bounded_z(x):
    return np.clip(zdoc(x), -3, 3) / 3

def counts(vocabulary=None):
    return CountVectorizer(vocabulary=vocabulary, ngram_range=(1,2), max_features=14000,
                           token_pattern=r"(?u)\b\w+\b", dtype=np.int32)

class Features:
    def __init__(self, words, idf):
        self.cv = counts({word:i for i,word in enumerate(words)})
        self.idf = np.asarray(idf, dtype=np.float32)

    @classmethod
    def fit(cls, bank):
        docs = [node for d,l in bank for node in d["nodes"]]
        docs.extend(sorted({q for d,l in bank for q in d["queries"]}))
        cv = counts()
        x = cv.fit_transform(docs)
        words = cv.get_feature_names_out().tolist()
        idf = (1 + np.log((1+x.shape[0]) / (1+np.asarray((x>0).sum(axis=0)).ravel()))).astype(np.float32)
        return cls(words,idf), words

    def encode(self, texts):
        x = self.cv.transform(texts).astype(np.float32)
        x.data = (1 + np.log(x.data)) * self.idf[x.indices]
        return normalize(x, copy=False).tocsr()

class Projector:
    def __init__(self):
        self.device = "cpu"
        self.note = ""
        self.calls = 0
        self.runtime = {}
        try:
            import torch
            self.torch = torch
            self.runtime = {"torch":str(torch.__version__),"cuda_build":torch.version.cuda}
            if torch.cuda.is_available():
                mem = torch.cuda.get_device_properties(0).total_memory
                torch.cuda.set_per_process_memory_fraction(min(1,32*(1<<30)/mem),0)
                torch.backends.cuda.matmul.allow_tf32 = False
                test = torch.eye(2, dtype=torch.float32, device="cuda").to_sparse_csr()
                assert torch.allclose(torch.sparse.mm(test,torch.ones((2,1),device="cuda")),torch.ones((2,1),device="cuda"))
                self.device = "cuda"
                self.runtime["gpu"] = torch.cuda.get_device_name(0)
        except (ImportError, RuntimeError, NotImplementedError) as e:
            self.note = str(e)[:750]

    def bind(self, basis):
        basis = np.ascontiguousarray(basis.T, dtype=np.float32)
        if self.device == "cuda":
            return self.torch.as_tensor(basis, device="cuda")
        return basis

    def project(self, x, basis):
        self.calls += 1
        if self.device == "cpu":
            return np.asarray(x @ basis)
        t = self.torch
        x = x.sorted_indices()
        csr = t.sparse_csr_tensor(t.as_tensor(x.indptr.astype("int32",copy=False),device="cuda"),
              t.as_tensor(x.indices.astype("int32",copy=False),device="cuda"),
              t.as_tensor(x.data,device="cuda"), size=x.shape, device="cuda")
        return t.sparse.mm(csr,basis).cpu().numpy()

    def status(self):
        peak = self.torch.cuda.max_memory_allocated() if self.device == "cuda" else 0
        return {"device":self.device,"runtime":self.runtime,"fallback":self.note,"project_calls":self.calls,"peak_cuda_bytes":peak}

def term_lists(nodes):
    return [collections.Counter(re.findall(r"\w+", node.lower())) for node in nodes]

def bm25(nodes, queries):
    bags = term_lists(nodes)
    n = len(nodes)
    df = collections.Counter(w for b in bags for w in b)
    lengths = np.array([sum(b.values()) for b in bags])
    k = 1.2 * (0.25 + 0.75 * lengths / max(1, lengths.mean()))
    outputs = []
    for q in term_lists(queries):
        out = np.zeros(n)
        for word,c in q.items():
            if word not in df:
                continue
            tf = np.array([b.get(word,0) for b in bags])
            weight = math.log1p((n-df[word]+0.5)/(df[word]+0.5))
            out += c * weight * tf * 2.2 / (tf + k)
        outputs.append(out)
    return np.asarray(outputs)

def base_bank(bank, f):
    from scipy.sparse import vstack
    topics = sorted({q for d,l in bank for q in d["queries"]})
    enc = [f.encode(d["nodes"]) for d,l in bank]
    styles = np.vstack([unit(x.mean(axis=0)).ravel() for x in enc])
    names, linear, pools, positive, style_ids, accounting = [], [], [], [], [], []
    for q in topics:
        xx, yy, ww, pos, ds = [], [], [], [], []
        seen, by_doc = set(), set()
        for i,(d,l) in enumerate(bank):
            if q not in d["queries"]:
                continue
            index = d["queries"].index(q)
            gold = l["gold"][index]
            y = np.zeros(enc[i].shape[0], dtype=np.int8)
            y[gold] = 1
            if not (y.any() and (y == 0).any()):
                continue
            by_doc.add(i)
            seen.update(" ".join(d["nodes"][j].lower().split()) for j in gold)
            xx.append(enc[i])
            yy.append(y)
            ww.append(np.where(y,12/len(gold),12/(len(y)-len(gold))))
            pos.append(enc[i][gold])
            ds.extend([i]*len(gold))
        if len(seen) < 9 or len(by_doc) < 3:
            continue
        model = LogisticRegression(C=6,solver="liblinear",max_iter=200,random_state=4781)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always",ConvergenceWarning)
            model.fit(vstack(xx),np.concatenate(yy),sample_weight=np.concatenate(ww))
        p = vstack(pos).tocsr()
        names.append(q)
        linear.append(model.coef_[0])
        pools.append(unit(p.mean(axis=0)).ravel())
        positive.append(p)
        style_ids.append(np.array(ds))
        accounting.append({"topic":q,"documents":len(by_doc),"unique_gold":len(seen),"positive_occurrences":p.shape[0],
                           "linear_iterations":int(model.n_iter_[0]),"linear_convergence_warning":any(issubclass(w.category,ConvergenceWarning) for w in caught)})
    assert names
    shared = {"hyp":f.encode(names).toarray(),"pool":np.asarray(pools,dtype=np.float32),
              "linear":np.asarray(linear,dtype=np.float32)}
    return names, shared, positive, style_ids, styles, accounting

def clusters(pos, doc_ids, styles, seed):
    components, priors, family, iterations = [], [], [], []
    for x, ids in zip(pos,doc_ids,strict=True):
        km = KMeans(n_clusters=3,init="k-means++",n_init=1,random_state=seed,max_iter=200,algorithm="lloyd").fit(x)
        mass = np.bincount(km.labels_,minlength=3)
        assert np.all(mass > 0)
        components.append(unit(km.cluster_centers_))
        priors.append(mass/mass.sum())
        family.append(np.vstack([unit(styles[np.unique(ids[km.labels_==k])].mean(0)) for k in range(3)]))
        iterations.append(int(km.n_iter_))
    return {"mu":np.asarray(components,dtype=np.float32),"pi":np.asarray(priors,dtype=np.float32),
            "style":np.asarray(family,dtype=np.float32),"kmeans_iter":np.asarray(iterations)}

def background_samples(ref, f, topics):
    from scipy.sparse import vstack
    by_topic = [[] for _ in topics]
    for d,l in ref:
        x = f.encode(d["nodes"])
        for q, pos in zip(d["queries"],l["gold"],strict=True):
            if q not in topics:
                continue
            gold = set(pos)
            neg = [i for i in range(x.shape[0]) if i not in gold]
            sample = sorted(neg,key=lambda i:salted("A07-bg/",d["id"]+"/"+q+"/"+str(i)))[:24]
            if sample:
                by_topic[topics.index(q)].append(x[sample])
    return [vstack(part).tocsr() if part else None for part in by_topic]

def reference_tables(bg, shared, model, projector):
    counts = np.array([0 if x is None else x.shape[0] for x in bg])
    table = np.zeros((len(bg),4,max(1,int(counts.max()))),dtype=np.float32)
    for h,x in enumerate(bg):
        if x is not None:
            basis = np.vstack((shared["pool"][h], model["mu"][h]))
            vals = projector.project(x,projector.bind(basis))
            table[h,:,:x.shape[0]] = np.sort(vals,axis=0).T
    return {"ref_table":table,"ref_n":counts}

def calibrate(values, reference):
    if reference.size < 8:
        return np.clip(values,0,1)
    n = reference.size
    # Quantize cosine equally on both sides to give repeated vectors stable ties across devices.
    ordered = np.round(reference,6)
    below = np.searchsorted(ordered,np.round(values,6),side="left")
    return np.clip(-np.log((1+n-below)/(1+n))/np.log(101),0,1)

def smooth(raw, log_gate):
    return logsumexp(log_gate[:,None,:,:]+4*raw[None,:,:,:],axis=-1)/4

class Scorer:
    def __init__(self, features, shared, state, projector):
        self.f, self.p, self.st = features, projector, state
        self.h,dim = shared["hyp"].shape
        self.node_basis = projector.bind(np.vstack((shared["linear"],shared["pool"],state["mu"].reshape(-1,dim))))
        self.q_basis = projector.bind(np.vstack((shared["hyp"],shared["pool"],state["mu"].reshape(-1,dim))))
        self.styles = state["style"].reshape(-1,dim)

    def features(self, nodes, queries):
        x = self.f.encode(nodes)
        q = self.f.encode(queries)
        nv = self.p.project(x,self.node_basis)
        qv = self.p.project(q,self.q_basis)
        h,n = self.h,len(nodes)
        w = softmax(10*(0.8*qv[:,:h]+0.2*qv[:,h:2*h]),axis=-1)
        raw = np.clip(nv[:,2*h:].reshape(n,h,3),0,1)
        calibrated = np.empty_like(raw)
        pooled = np.empty((n,h),dtype=np.float32)
        for i, count in enumerate(self.st["ref_n"]):
            refs = self.st["ref_table"][i,:,:count]
            pooled[:,i] = calibrate(nv[:,h+i],refs[0])
            for k in range(3):
                calibrated[:,i,k] = calibrate(raw[:,i,k],refs[k+1])
        doc_style = unit(x.mean(axis=0)).ravel()
        style_sim = (self.styles@doc_style).reshape(h,3)
        gate0 = 6*qv[:,2*h:].reshape(len(queries),h,3)+0.5*np.log(self.st["pi"])[None,:,:]
        def log_gate(g):
            return g-logsumexp(g,axis=-1,keepdims=True)
        active = log_gate(gate0+4*style_sim[None,:,:])
        uniform = np.zeros_like(active)-math.log(3)
        def route(v):
            return np.einsum("qh,qnh->qn",w,v,optimize=True)
        mx = np.max(calibrated[None,:,:,:]+(active[:,None,:,:]+math.log(3))/4,axis=-1)
        residuals = {"r2":route(smooth(calibrated,active)),"maxsim":route(mx),
                     "uniform":route(smooth(calibrated,uniform)),"pool":w@pooled.T,
                     "raw":route(smooth(raw,active)),"no_style":route(smooth(calibrated,log_gate(gate0)))}
        return (zdoc(bm25(nodes,queries)),zdoc(w@nv[:,:h].T),
                {name:bounded_z(scores) for name,scores in residuals.items()})

def ce(scores, gold):
    return np.mean([logsumexp(s)-s[g].mean() for s,g in zip(scores,gold,strict=True)])

def fit_base(pre):
    def obj(b):
        losses = [ce(b[0]*a+b[1]*s,labels) for a,s,_,labels in pre]
        return np.mean(losses)+0.01*((b[0]-1)**2+(b[1]-1)**2)
    result = minimize(obj,[1.,1.],method="L-BFGS-B",bounds=[(0,3),(0,3)],options={"ftol":1e-11})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x, float(result.fun)

def fit_lambdas(pre, beta, fixed_pool=None):
    bases = [beta[0]*a+beta[1]*s for a,s,_,_ in pre]
    out = {}
    for name in RESIDUAL:
        if name == "pool" and fixed_pool is not None:
            out[name] = fixed_pool
            continue
        def obj(lam):
            losses = [ce(b+lam*item[2][name],item[3]) for b,item in zip(bases,pre,strict=True)]
            return np.mean(losses)+0.01*lam*lam
        res = minimize_scalar(obj,bounds=(0,2),method="bounded",options={"xatol":0.00003})
        if not res.success:
            raise RuntimeError(res.message)
        out[name] = float(min((0.,float(res.x),2.),key=obj))
    return out

def final_scores(features, beta, lambdas):
    raw, lin, inc = features
    b = beta[0]*raw+beta[1]*lin
    scores = {"bm25":raw,"base":b}
    scores.update({name:b+lambdas[name]*inc[name] for name in RESIDUAL})
    scores["same_flat"] = b+lambdas["r2"]*inc["uniform"]
    scores["same_donor"] = b+lambdas["r2"]*np.roll(inc["r2"],1,axis=0)
    return scores

def write_npz(path, arrays):
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_name(path.name+".writing")
    with tmp.open("xb") as f:
        np.savez_compressed(f,**arrays)
    os.replace(tmp,path)

def load_npz(path):
    with np.load(path,allow_pickle=False) as f:
        return {k:f[k] for k in f.files}
