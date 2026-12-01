"""Secondary mechanism audit using frozen weights. No parameter fitting."""
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
from scipy.special import expit
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"source"))
from io_core import R,SEEDS,iterrows,jsonout,now,read,src
from representation import Device,Encoder,kernel,lme,percentile,prepare
from text_units import digest

def main():
    assert (R/"predictions/dev/seal.json").is_file() and (R/"results/dev.json").is_file()
    with np.load(R/"weights/shared.npz",allow_pickle=False) as f:shared={k:f[k] for k in f.files}
    rt=Device(cpu=True);encoder=Encoder(next(iterrows(R/"weights/terms.jsonl.gz")),shared["idf"])
    docs=iterrows(src("dev","input"));labs=iterrows(src("dev","labels"))
    sample=sorted(zip(docs,labs,strict=True),key=lambda dl:digest("A10-window-diagnosis/"+dl[0]["id"]))[:120]
    seed=SEEDS[0]
    params=read(R/"weights"/(str(seed)+".json"))
    anchor=encoder.query(params["outcome_anchors"])
    with np.load(R/"weights"/(str(seed)+".npz"),allow_pickle=False) as f:w=f["projection"]
    results=defaultdict(list);instances=0;queries=0;hard_cases=0
    for d,l in sample:
        p=prepare(d,encoder,shared)
        v=rt.project(kernel(p["q"],anchor),w)
        learned=np.maximum(0,(p["wx"]@v.T).T)
        a=percentile((.5*(learned+p["local"])).reshape(p["b"].shape))
        b=p["b"]
        # Use the registered middle response channels for the diagnostic.
        left=expit((a-.6)/.075);right=expit((b-.4)/.12)
        aligned=lme(left*right,2)
        free=lme((left[:,:,:,None]*right[:,:,None,:]).reshape(len(a),a.shape[1],9),2)
        paper=defaultdict(list)
        for i,marks in enumerate(l["windows"]):
            queries+=1;within=defaultdict(list)
            g=set(l["gold"][i])
            for j,kk in marks:
                neg=[h for h in range(3) if h not in kk]
                if not kk or not neg:continue
                instances+=1
                for n,ar in (("outcome_window_AUC",left),("report_window_AUC",right),("joint_window_AUC",left*right)):
                    diff=ar[i,j,kk][:,None]-ar[i,j,neg][None,:]
                    within[n].append(float((np.where(abs(diff)<1e-10,.5,diff>0)).mean()))
            for n,vs in within.items():paper[n].append(float(np.mean(vs)))
            candidate=[j for j in range(len(d["nodes"])) if j not in g]
            if candidate:
                best=max(candidate,key=lambda j:p["bm"][i,j])
                delta=aligned[i]-free[i]
                paper["gold_aligned_minus_free"].append(float(delta[sorted(g)].mean()))
                paper["lexical_distractor_aligned_minus_free"].append(float(delta[best]))
                paper["extra_space_separation"].append(float(delta[sorted(g)].mean()-delta[best]))
                hard_cases+=1
        for n,vs in paper.items():results[n].append(float(np.mean(vs)))
    summary={}
    rng=np.random.default_rng(10101989)
    for n,vs in results.items():
        z=np.array(vs); ix=rng.integers(0,len(z),size=(10000,len(z)))
        summary[n]={"papers":len(vs),"paper_weighted_mean":float(z.mean()),"descriptive_ci":np.quantile(z[ix].mean(axis=1),[.025,.975]).tolist()}
    result={"utc":now(),"phase":"post-score diagnostic, outside gate","seed":seed,"articles_sampled":len(sample),
        "questions":queries,"eligible_gold_block_instances":instances,"hard_distractor_queries":hard_cases,"results":summary,
        "units":"Within a gold block, compare each marked window to each unmarked window, ties=0.5. Average blocks per question, then per paper. Local score difference uses the registered middle threshold before document standardization."}
    jsonout(R/"desktop/window_diagnosis.json",result)
    print(result)
if __name__=="__main__":main()
