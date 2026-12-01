"""Cross-device replay of every A04 blind development ranking from sealed weights."""
import datetime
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
from encoding import pack
from model import ARMS,SEEDS,Ranker

def obj(p):
    with (ROOT/p).open(encoding="utf8") as f:
        return json.load(f)
def rows(p,op=open):
    with op(ROOT/p,"rt",encoding="utf8") as f:
        return [json.loads(l) for l in f]
def hx(p):
    with (ROOT/p).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()
def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    end=1796054400    # 2026-11-30T16:00:00Z
    assert datetime.datetime.fromtimestamp(end,datetime.timezone.utc).isoformat()=="2026-11-30T16:00:00+00:00"
    seal=obj("checkpoint_seal.json")
    prereg=obj("preanalysis_commitment.json")
    assert seal["code"]==prereg["files"] and all(hx(p)==h for p,h in prereg["files"].items())
    assert all(hx("checkpoints/"+p)==h for p,h in seal["files"].items())
    with gzip.open(ROOT/"checkpoints/vocabulary.json.gz","rt",encoding="utf8") as f:
        lang=json.load(f)
    docs=rows("data/dev/inputs.jsonl")
    cache={}
    fs=[pack(d,lang,torch.device("cpu"),cache) for d in docs]
    labels=rows("data/dev/labels.jsonl")
    before=obj("predictions/dev_before_labels.json")
    start=time.monotonic()
    results={}
    with torch.no_grad():
        for seed in SEEDS:
            for arm in (*ARMS,"bm25"):
                if time.time()>=end:
                    raise SystemExit("local deadline reached")
                model=None
                if arm!="bm25":
                    model=Ranker(len(lang["vocab"]),arm).eval()
                    saved=torch.load(ROOT/"checkpoints"/f"{arm}_{seed}.pt",weights_only=True,map_location="cpu")
                    model.load_state_dict(saved["model"])
                for suffix,mode in [(arm,"")]+([("r2_no_pair","no_pair"),("r2_swap_dense","swap_dense")] if arm=="r2" else []):
                    name=f"dev_{suffix}_{seed}.jsonl.gz"
                    assert before["rank_hashes"][name]==hx("predictions/"+name)
                    gpu=rows("predictions/"+name,gzip.open)
                    counts={"queries":0,"identical_full_rank":0,"identical_top1":0,"different_gold_position":0,"max_score_gap_disagreeing_top":0.}
                    for d,b,y,s in zip(docs,fs,labels,gpu,strict=True):
                        assert d["id"]==y["id"]==s["id"]
                        score=b["bm"].scatter(1,b["source"][:,None],-1.e4) if arm=="bm25" else model(b,mode)
                        z=score.numpy()
                        raw=np.argsort(-z,axis=1,kind="stable").tolist()
                        for qi,(order,prior,source,gold) in enumerate(zip(raw,s["rank"],d["source_mask"],y["gold"],strict=True)):
                            rank=[idx for idx in order if idx!=source]
                            counts["queries"]+=1
                            counts["identical_full_rank"]+=int(rank==prior)
                            counts["identical_top1"]+=int(rank[0]==prior[0])
                            counts["different_gold_position"]+=int(rank.index(gold)!=prior.index(gold))
                            if rank[0]!=prior[0]:
                                counts["max_score_gap_disagreeing_top"]=max(counts["max_score_gap_disagreeing_top"],float(z[qi,rank[0]]-z[qi,prior[0]]))
                    results[f"{seed}/{suffix}"]=counts
    total={k:sum(v[k] for v in results.values()) for k in ("queries","identical_full_rank","identical_top1","different_gold_position")}
    record={"utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"torch_cpu":str(torch.__version__),"seconds":time.monotonic()-start,
            "original_device":seal["device"],"primary_gate_unchanged":True,"by_seed_and_method":results,"totals":total}
    with (ROOT/"cpu_replay.json").open("x",encoding="utf8") as f:
        json.dump(record,f,indent=2,ensure_ascii=False)
    print(total)
if __name__=="__main__":
    main()
