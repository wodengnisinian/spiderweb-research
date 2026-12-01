"""Post-registration diagnostic. It reads only fit examples and sealed A02 checkpoints."""
import os
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[k]="1"
from pathlib import Path
from datetime import datetime,timezone
import json,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"source"))
import numpy as np
from ranker import SEEDS, features, one, sm
def readj(p):
    with p.open(encoding="utf8") as f:return json.load(f)
def only_fit(event,args):
    if event!="open" or not isinstance(args[0],(str,bytes,os.PathLike)):return
    p=Path(os.fsdecode(args[0])).resolve()
    if ROOT in p.parents:
        rel=p.relative_to(ROOT).as_posix()
        assert rel.startswith(("source/","data/fit/","checkpoints/","拟合集诊断/")),rel
    elif not (Path(sys.base_prefix).resolve() in p.parents):
        raise PermissionError(str(p))
def run():
    sys.addaudithook(only_fit)
    ck=ROOT/"checkpoints";d=readj(ck/"language.json")
    lang=(d["df"],d["section_count"],{w:i for i,w in enumerate(d["terms"])},np.load(ck/"contexts.npy",allow_pickle=False))
    ps=[np.load(ck/("r2_"+str(seed)+".npy"),allow_pickle=False) for seed in SEEDS]
    fit=ROOT/"data/fit"
    with (fit/"inputs.jsonl").open(encoding="utf8") as x,(fit/"labels.jsonl").open(encoding="utf8") as y:
        pairs=[(json.loads(l),json.loads(m)) for l,m in zip(x,y,strict=True)]
    docs=[];dominated_errors=total_errors=total=dominated=0;examples=[]
    for doc,label in pairs:
        assert doc["id"]==label["id"]
        data=features(doc,lang);stats=[]
        for ex,gold in zip(data,label["gold"],strict=True):
            feats,local,_,_,bm,_=ex;total+=1
            base=np.vstack((bm,local))
            delta=base-base[:,gold,None]
            dominated_by=np.where((delta>=0).all(axis=0)&(delta>1.e-10).any(axis=0))[0]
            has=bool(len(dominated_by));dominated+=int(has)
            fits=[];moves=[];concentration=[]
            for p in ps:
                live=one(p,ex,"r2");pred=int(np.argmax(live));swapped=int(np.argmax(one(p,ex,"r2","swap")))
                correct=pred==gold
                if has:assert np.all(live[dominated_by]>live[gold])
                total_errors+=int(not correct);dominated_errors+=int(has and not correct)
                fits.append(correct);moves.append(pred!=swapped)
                a=sm(feats @ p[7:12]);concentration.append(float(np.abs(a-1/len(a)).sum()/2))
            stats.append([np.mean(fits),np.argmax(bm)==gold,has,np.mean(moves),np.mean(concentration)])
            if has:examples.append({"fit_id":doc["id"],"question_index":len(stats)-1,"dominant_competitors":len(dominated_by)})
        docs.append(np.mean(stats,axis=0))
    av=np.mean(docs,axis=0)
    result={"utc":datetime.now(timezone.utc).isoformat(),"scope":"A02 fit only, descriptive post-hoc diagnostic",
        "fit_documents":len(docs),"fit_questions":total,"fit_top1_r2":av[0],"fit_top1_bm25":av[1],
        "dominated_questions":dominated,"document_averaged_monotone_top1_ceiling":1-av[2],
        "all_seed_wrong_predictions":total_errors,"errors_with_dominating_competitor":dominated_errors,
        "same_question_gate_rotation_changes_winner":av[3],"mean_gate_total_variation_from_uniform":av[4],
        "witnesses":examples}
    with (Path(__file__).parent/"fit_only_diagnostics.json").open("x",encoding="utf8") as f:
        json.dump(result,f,indent=2,ensure_ascii=False)
    print(json.dumps({k:v for k,v in result.items() if k!="witnesses"},ensure_ascii=False))
if __name__=="__main__":run()
