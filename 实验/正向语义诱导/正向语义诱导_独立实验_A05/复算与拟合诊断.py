"""Replay A05 on a second device and diagnose the bounded readout on fit articles only."""
from datetime import datetime,timezone
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"source"))
from ranker import ARMS,MODES,SEEDS,Ranker
from features import pack
def read(p):
    with (ROOT/p).open(encoding="utf8") as f:return json.load(f)
def rows(p):
    stream=gzip.open if str(p).endswith(".gz") else open
    with stream(ROOT/p,"rt",encoding="utf8") as f:return [json.loads(x) for x in f]
def sha(p):
    with (ROOT/p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def checktime():
    if time.time()>=1796054400:raise SystemExit("midnight boundary reached")
def main():
    mode=sys.argv[1];assert mode in ("fit","dev")
    checktime()
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    ck=read("checkpoint_seal.json")
    frozen=read("preanalysis_commitment.json")["files"]
    assert all(sha(p)==h for p,h in frozen.items()) and all(sha("checkpoints/"+p)==h for p,h in ck["files"].items())
    ds=rows(f"data/{mode}/inputs.jsonl");ys=rows(f"data/{mode}/labels.jsonl")
    batches=[pack(d,torch.device("cpu")) for d in ds]
    results={};start=time.monotonic()
    if mode=="dev":seal=read("predictions/dev_before_labels.json")["rank_sha256"]
    with torch.no_grad():
        for seed in SEEDS:
            for arm in (("r2",) if mode=="fit" else (*ARMS,"bm25")):
                checktime()
                model=None
                if arm!="bm25":
                    model=Ranker(arm).eval()
                    model.load_state_dict(torch.load(ROOT/"checkpoints"/f"{arm}_{seed}.pt",weights_only=True,map_location="cpu")["model"])
                if mode=="fit":
                    doc_metrics=[]
                    for b,lab in zip(batches,ys,strict=True):
                        g=torch.tensor(lab["gold"]);score=model(b);mean=model(b,"no_balance");perm=model(b,"shift_windows")
                        winner=score.argmax(1);plain=mean.argmax(1)
                        delta=score-mean
                        a=mean.topk(2,dim=1).values
                        stable=a[:,0]-a[:,1]>(delta.amax(1)-delta.amin(1))
                        ms=(winner==g,plain==g,perm.argmax(1)==g,b["bm"].argmax(1)==g,winner!=plain,
                            (winner==g)&(plain!=g),(winner!=g)&(plain==g),stable,b["mask"][g].sum(1)>=2)
                        doc_metrics.append([float(m.float().mean()) for m in ms])
                    keys=("r2","no_balance","shift_windows","bm25","top1_changed_by_balance","balance_fixes","balance_breaks",
                          "provably_invariant_by_margin_bound","multi_window_gold")
                    results[str(seed)]=dict(zip(keys,np.asarray(doc_metrics).mean(0).tolist()))
                    results[str(seed)]["lambda"]=float(.1+.8*model.balance.sigmoid())
                    continue
                for name,setting in [(arm,"")]+([("r2_"+m,m) for m in MODES] if arm=="r2" else []):
                    fname=f"dev_{name}_{seed}.jsonl.gz";path="predictions/"+fname
                    assert seal[fname]==sha(path)
                    raw=rows(path);counts=[0,0,0,0]
                    for d,b,lab,r in zip(ds,batches,ys,raw,strict=True):
                        assert d["id"]==r["id"]==lab["id"]
                        z=b["bm"] if arm=="bm25" else model(b,setting)
                        rank=np.argsort(-z.numpy(),axis=1,kind="stable").tolist()
                        for ours,theirs,g in zip(rank,r["rank"],lab["gold"],strict=True):
                            counts[0]+=1;counts[1]+=int(ours==theirs);counts[2]+=int(ours[0]==theirs[0]);counts[3]+=int(ours.index(g)!=theirs.index(g))
                    results[f"{seed}/{name}"]=dict(zip(("query_rankings","complete_order_equal","first_equal","gold_rank_different"),counts))
    first=next(iter(results.values()))
    totals={k:float(np.mean([v[k] for v in results.values()])) if mode=="fit" else sum(v[k] for v in results.values()) for k in first}
    out={"mode":mode,"utc":datetime.now(timezone.utc).isoformat(),"cpu_torch":str(torch.__version__),"elapsed_seconds":time.monotonic()-start,
         "articles":len(ds),"queries":sum(len(d["queries"]) for d in ds),"per_seed":results,"summary":totals}
    name="fit_readout_diagnostic.json" if mode=="fit" else "cpu_replay.json"
    with (ROOT/name).open("x",encoding="utf8") as f:json.dump(out,f,ensure_ascii=False,indent=2)
    print(json.dumps(totals),flush=True)
if __name__=="__main__":main()
