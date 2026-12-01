"""Cross-device replay and fit-only test of inclusion ranking versus unordered pair probability."""
from datetime import datetime,timezone
from pathlib import Path
import gzip
import hashlib
import json
import sys
import time
import numpy as np
import torch
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R/"source"))
from model import ARMS,INTERVENTIONS,SEEDS,Model,pack
def read(p):
    with (R/p).open(encoding="utf8") as f:return json.load(f)
def rows(p):
    op=gzip.open if str(p).endswith(".gz") else open
    with op(R/p,"rt",encoding="utf8") as f:return [json.loads(l) for l in f]
def sha(p):
    with (R/p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def avgwork(data,ids):
    return np.mean([np.mean(np.asarray(data)[ids==w],axis=0) for w in sorted(set(ids))],axis=0)
def main():
    mode=sys.argv[1];assert mode in ("fit","dev","confirm_a","confirm_b")
    assert time.time()<1796054400
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    ck=read("checkpoint_seal.json")
    assert ck["lock"]==sha("preanalysis_commitment.json") and all(sha("checkpoints/"+k)==v for k,v in ck["files"].items())
    assert all(sha(k)==v for k,v in read("preanalysis_commitment.json")["files"].items())
    ds=rows(f"data/{mode}/inputs.jsonl");labs=rows(f"data/{mode}/labels.jsonl");work=np.array([d["work"] for d in ds])
    features=[pack(d,torch.device("cpu")) for d in ds];records={}
    start=time.monotonic()
    if mode!="fit":seal=read("predictions/"+mode+"_before_labels.json")["predictions"]
    with torch.no_grad():
        for seed in SEEDS:
            for arm in (("r2",) if mode=="fit" else (*ARMS,"bm25")):
                if time.time()>=1796054400:raise SystemExit("midnight")
                m=None
                if arm!="bm25":
                    m=Model(arm).eval()
                    state=torch.load(R/"checkpoints"/f"{arm}_{seed}.pt",map_location="cpu",weights_only=True)
                    m.load_state_dict(state["model"])
                if mode=="fit":
                    vals=[]
                    for b,l in zip(features,labs,strict=True):
                        scores,lg=m(b,training_loss=True);prob=lg.exp();v=prob[:,0];z=prob[:,1]
                        joint=v[:,:,None]*z[:,None,:]+z[:,:,None]*v[:,None,:]
                        tr=torch.triu_indices(joint.shape[1],joint.shape[2],offset=1)
                        ix=joint[:,tr[0],tr[1]].argmax(-1)
                        pair=tr[:,ix].T
                        truth=torch.tensor(l["gold"])
                        def top(s):return s.topk(2,dim=1).indices.sort(dim=1).values
                        def exact(p):return (p==truth).all(1)
                        incl=top(scores);pooled=top(m(b,"collapse"));lex=top(b["bm"]);donor=top(m(b,"donor"))
                        alternate=exact(pair);both=exact(incl)
                        overlap=(v*z).sum(-1)
                        tv=.5*(v-z).abs().sum(-1)
                        winner1=v.argmax(1)==z.argmax(1)
                        measures=(both,exact(pooled),exact(lex),exact(donor),alternate,(incl!=pair).any(1),
                                  alternate&~both,both&~alternate,(incl!=pooled).any(1),overlap,tv,winner1)
                        vals.append([float(x.float().mean()) for x in measures])
                    keys=("union_complete2","collapsed_complete2","bm25_complete2","donor_complete2","posthoc_joint_map_complete2",
                          "map_and_inclusion_choose_different_set","map_fixes","map_breaks","collapse_changes_set",
                          "same_sentence_prob_mass","role_total_variation","same_top_sentence_for_roles")
                    records[str(seed)]=dict(zip(keys,avgwork(vals,work).tolist()))
                    continue
                for name,setting in [(arm,"")]+([("r2_"+s,s) for s in INTERVENTIONS] if arm=="r2" else []):
                    fname=f"{mode}_{name}_{seed}.jsonl.gz";path="predictions/"+fname
                    assert sha(path)==seal[fname];raw=rows(path);counts=[0]*6
                    for b,d,y,row in zip(features,ds,labs,raw,strict=True):
                        assert d["id"]==row["id"]==y["id"]
                        scores=m(b,setting) if m is not None else b["bm"]
                        rank=np.argsort(-scores.numpy(),axis=1,kind="stable").tolist()
                        for ours,th,g in zip(rank,row["rank"],y["gold"],strict=True):
                            counts[0]+=1;counts[1]+=int(ours==th);counts[2]+=int(ours[0]==th[0])
                            counts[3]+=int(set(ours[:2])==set(th[:2]))
                            counts[4]+=int((set(ours[:2])==set(g))!=(set(th[:2])==set(g)))
                            counts[5]+=int(any(ours.index(t)!=th.index(t) for t in g))
                    records[f"{seed}/{name}"]=dict(zip(("rankings","entire_order_equal","first_equal","top_two_set_equal","primary_outcome_different","any_gold_position_different"),counts))
    totals={k:float(np.mean([v[k] for v in records.values()])) if mode=="fit" else sum(v[k] for v in records.values()) for k in next(iter(records.values()))}
    out={"utc":datetime.now(timezone.utc).isoformat(),"stage":mode,"cpu_torch":str(torch.__version__),"per_seed":records,
         "report_kind":"fit-only posthoc mechanism diagnosis" if mode=="fit" else "independent device replay","summary":totals,
         "elapsed_seconds":time.monotonic()-start,"registered_results_untouched":True}
    path=R/("fit_set_diagnostic.json" if mode=="fit" else "cpu_replay_"+mode+".json")
    with path.open("x",encoding="utf8") as f:json.dump(out,f,indent=2)
    print(json.dumps(totals),flush=True)
if __name__=="__main__":main()
