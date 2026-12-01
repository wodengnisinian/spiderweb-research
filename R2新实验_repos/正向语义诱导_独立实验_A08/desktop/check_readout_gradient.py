"""Post-run engineering audit of the fitted readout on its original training partition only."""
from pathlib import Path
import json
import sys
import datetime

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"source"))
from io_tools import R, SEEDS, load_rows, path, read, save
from matching import Text, features, unit, target, loss
import numpy as np
from scipy.special import softmax

class CPU:
    def project(self,x,w):
        return unit(x@w)

def main():
    d=load_rows(path("readout","visible"))
    l=load_rows(path("readout","gold"))
    w=load_rows(R/"weights/words.jsonl.gz")[0]["words"]
    with np.load(R/"weights/idf.npz",allow_pickle=False) as f:
        text=Text(w,f["idf"])
    docs=[text.paper(p["nodes"],p["queries"]) for p in d]
    true=[target(v["gold"],len(p["nodes"])) for p,v in zip(d,l,strict=True)]
    output=[]
    for seed in SEEDS:
        with np.load(R/("weights/"+str(seed)+".npz"),allow_pickle=False) as z:
            wq,wd=z["question"],z["evidence"]
        beta=np.array(read(R/("weights/"+str(seed)+".json"))["beta"],dtype=np.float64)
        vals=[features(p,CPU(),wq,wd)[:2] for p in docs]
        vals=[(b.astype(np.float64),s.astype(np.float64)) for b,s in vals]
        grads=[]
        for (b,s),labels in zip(vals,true,strict=True):
            pred=softmax(beta[0]*b+beta[1]*s,axis=1)
            grads.append([((pred-labels)*feature).sum(axis=1).mean() for feature in (b,s)])
        deriv=np.mean(grads,axis=0)+.02*(beta-1)
        def obj(delta):
            u=beta+np.array([0.,delta])
            return np.mean([loss(u[0]*b+u[1]*s,y) for (b,s),y in zip(vals,true,strict=True)])+.01*((u-1)**2).sum()
        output.append({"seed":seed,"frozen_beta":beta.tolist(),"analytic_gradient":deriv.tolist(),
                       "finite_difference_second_central_1e-4":float((obj(1e-4)-obj(-1e-4))/2e-4)})
    save(R/"desktop"/"training_gradient_audit.json",{"utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
      "partition":"original readout training only","per_seed":output,"weights_or_rankings_modified":False,
      "heldout_data_access":False,"execution_numpy":np.__version__})
    print(json.dumps(output))
if __name__=="__main__":
    main()
