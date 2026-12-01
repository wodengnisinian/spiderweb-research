"""Paired, document-level evaluation. No function here fits or selects model parameters."""
import gzip
import json
import time
import numpy as np
from model import ARMS, SEEDS, bm25, encode, forward, batch, predict
from corpus import ROOT, YES, oracle

CONTROLS=("bm25","pool","uniform_multi","r2_swap")
BLOCK=250

def bootstrap(values,genres):
    strata=[values[genres==g] for g in (0,1)]
    rng=np.random.default_rng(8946227)
    draws=[]
    for _ in range(10_000//BLOCK):
        sampled=[a[rng.integers(len(a),size=(BLOCK,len(a)))].sum(axis=1) for a in strata]
        draws.append((sampled[0]+sampled[1])/len(values))
    return [float(x) for x in np.quantile(np.concatenate(draws),[.025,.975])]

def rank_metrics(ranks,gold):
    at=(ranks==gold[:,:,None]).argmax(axis=-1)+1
    return np.stack(((at==1).mean(axis=1), (at<=3).mean(axis=1), (1/at).mean(axis=1),
                     (at==1).all(axis=1)),axis=-1)

def assess(split,rows,vocab,checkpoints):
    started=time.perf_counter()
    enc=encode(rows,vocab); gold=np.asarray([y for _,y in rows]); genres=np.asarray([d["genre"] for d,_ in rows])
    methods=(*ARMS,"r2_uniform","r2_swap","bm25","grammar_oracle")
    metrics={a:[] for a in methods}; lexical=np.array([bm25(d) for d,_ in rows])
    privileged=np.zeros_like(lexical)
    for i,(doc,_) in enumerate(rows):
        privileged[i,np.arange(3),oracle(doc)]=1
    rankfile=ROOT/"predictions"/(split+".jsonl.gz")
    docfile=ROOT/"predictions"/(split+"_document_metrics.jsonl.gz")
    gate_required=[]; swaps_hard=[]; fail_examples=[]; timing={a:0.0 for a in methods}
    for path in (rankfile,docfile): assert not path.exists()
    with gzip.open(rankfile,"xt",encoding="utf-8") as f, gzip.open(docfile,"xt",encoding="utf-8") as out:
        for seed in SEEDS:
            for method in methods:
                begin=time.perf_counter()
                if method=="bm25": scores=lexical
                elif method=="grammar_oracle": scores=privileged
                else:
                    arm=method if method in ARMS else "r2"
                    intervention=method.split("_",1)[1] if method in ("r2_uniform","r2_swap") else None
                    scores=predict(checkpoints[seed,arm],enc,arm,intervention)
                timing[method]+=time.perf_counter()-begin
                assert np.isfinite(scores).all()
                ranks=np.argsort(-scores,axis=-1,kind="stable")
                ms=rank_metrics(ranks,gold)
                metrics[method].append(ms)
                for i,(doc,y) in enumerate(rows):
                    f.write(json.dumps({"id":doc["id"],"seed":seed,"arm":method,"ranks":ranks[i].tolist()},separators=(",",":"))+"\n")
                    out.write(json.dumps({"id":doc["id"],"seed":seed,"arm":method,"measures":ms[i].tolist()},separators=(",",":"))+"\n")
                    if method=="r2":
                        # Accuracy against both same-document counterfactual alternatives, treating ties as half wins.
                        diffs=[scores[i,q,y[q]]-scores[i,q,y[q2]] for q in range(3) for q2 in range(3) if q!=q2]
                        swaps_hard.append(float(np.mean([1. if x>0 else .5 if x==0 else 0. for x in diffs])))
                        if seed==SEEDS[0] and ms[i,0]<1 and len(fail_examples)<12:
                            fail_examples.append({"id":doc["id"],"gold":y,"top1":ranks[i,:,0].tolist()})
            for i in range(0,len(rows),16):
                ids=np.arange(i,min(i+16,len(rows)))
                _,cache=forward(checkpoints[seed,"r2"],batch(enc,ids),"r2",cache=True)
                gates=cache[-2].reshape(len(ids),3,3)
                for idx,base in enumerate(ids):
                    for q,question in enumerate(rows[base][0]["questions"]):
                        required=[bool(set(clause.split()) & set(YES)) for clause in question.split("；")]
                        gate_required.append(float(gates[idx,q,required].sum()))
    names=("top1","recall3","mrr","all_three")
    by_arm={}
    for a,lst in metrics.items():
        metrics[a]=np.stack(lst)
        x=metrics[a]
        by_arm[a]={"all":dict(zip(names,x.mean(axis=(0,1)).tolist())),
                   "top1_by_seed":dict(zip(map(str,SEEDS),x[:,:,0].mean(axis=1).tolist())),
                   "top1_by_genre":{str(g):float(x[:,genres==g,0].mean()) for g in (0,1)}}
    contrasts={}
    for a in methods:
        if a=="r2": continue
        d=metrics["r2"][:,:,0]-metrics[a][:,:,0]
        triples=metrics["r2"][:,:,3]-metrics[a][:,:,3]
        contrasts[a]={"delta":float(d.mean()),"ci95":bootstrap(d.mean(axis=0),genres),
                      "per_seed":dict(zip(map(str,SEEDS),d.mean(axis=1).tolist())),
                      "triplet_delta":float(triples.mean()),"triplet_ci95":bootstrap(triples.mean(axis=0),genres)}
    devpass=all(contrasts[c]["delta"]>.03 for c in CONTROLS)
    confpass=all(contrasts[c]["delta"]>=.03 and contrasts[c]["ci95"][0]>0 and min(contrasts[c]["per_seed"].values())>0 for c in CONTROLS)
    triple_delta=by_arm["r2"]["all"]["all_three"]-max(by_arm[c]["all"]["all_three"] for c in ("bm25","uniform_multi","pool"))
    return {"split":split,"documents":len(rows),"queries":3*len(rows),"candidates":lexical.shape[-1],
            "arms":by_arm,"paired":contrasts,"dev_gate":bool(devpass),"confirmation_gate":bool(confpass and triple_delta>0),
            "triplet_margin_nonconditional_including_pool":float(triple_delta),"r2_required_alpha_mean":float(np.mean(gate_required)),
            "r2_hard_counterfactual_pairwise":float(np.mean(swaps_hard)),"failures_first_seed":fail_examples,
            "prediction_seconds_for_all_5_seeds":timing,"total_assessment_seconds":time.perf_counter()-started}
