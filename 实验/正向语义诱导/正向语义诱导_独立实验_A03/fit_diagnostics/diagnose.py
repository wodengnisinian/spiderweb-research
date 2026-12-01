"""A03 within-fit diagnosis with held-fold term associations; never loads development examples."""
import os
for var in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[var]="1"
import collections,datetime,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];SRC=ROOT/"source"
sys.path.insert(0,str(SRC));LIB=ROOT.with_name(ROOT.name+"_lib")/"packages"
if LIB.is_dir():sys.path.insert(1,str(LIB))
import numpy as np
from features import SEEDS,doc_text,estimate,compute
def restrict(ev,args):
    if ev in ("socket.connect","subprocess.Popen","os.system"):raise PermissionError(ev)
    if ev!="open" or not isinstance(args[0],(str,bytes,os.PathLike)):return
    p=Path(os.fsdecode(args[0])).resolve()
    if ROOT in p.parents:
        rel=p.relative_to(ROOT).as_posix()
        if not (rel.startswith(("source/","fit_diagnostics/","data/fit/","checkpoints/")) or rel=="checkpoint_seal.json"):raise PermissionError(rel)
    elif not any(r==p or r in p.parents for r in (Path(sys.base_prefix).resolve(),LIB,Path(np.__file__).resolve().parent.parent)):
        raise PermissionError(str(p))
def read(file):
    with file.open(encoding="utf8") as f:return json.load(f)
def main():
    sys.addaudithook(restrict)
    fit=ROOT/"data/fit";seal=read(ROOT/"checkpoint_seal.json")
    for p in fit.glob("*.jsonl"):assert hashlib.sha256(p.read_bytes()).hexdigest()==seal["fit_data"][p.name]
    with (fit/"inputs.jsonl").open(encoding="utf8") as x,(fit/"labels.jsonl").open(encoding="utf8") as z:
        pairs=[(doc_text(json.loads(l)),json.loads(y)) for l,y in zip(x,z,strict=True)]
    ds=[d for d,_ in pairs];labs=[y["gold"] for _,y in pairs]
    heads=read(ROOT/"checkpoints/heads.json");days=sorted({d["day"] for d in ds})
    date_stats=collections.defaultdict(list); events=collections.Counter()
    measures=("r2_hit","bm25_hit","maxsim_hit","winner_changed_shuffle_window","winner_changed_null_semantics",
              "winner_changed_drop_semantics","winner_changed_rotate_alpha","dominant_wrong_node","one_window_gold",
              "one_window_candidates","fraction_query_terms_with_associations","local_score_spread_vs_bm25_spread")
    for fold in (0,1):
        held=set(days[fold::2]); train=[i for i,d in enumerate(ds) if d["day"] not in held]
        lang=estimate([ds[i] for i in train],[labs[i] for i in train])
        for d,y in zip(ds,labs):
            if d["day"] not in held:continue
            per_q=[]
            for q,features,g in zip(d["q"],compute(d,lang),y,strict=True):
                f=features["r2"];delta=f-f[g];dom=bool(np.any((delta>=0).all(axis=1)&(delta>1e-10).any(axis=1)))
                events["questions"]+=1;events["dominated"]+=dom
                by_seed=[]
                for s in SEEDS:
                    h=np.logaddexp(0,np.asarray(heads["r2_"+str(s)]));top=int(np.argmax(f@h))
                    if dom:assert top!=g
                    events["wrong_predictions"]+=int(top!=g);events["wrong_with_dominance"]+=dom
                    def changed(m):return int(np.argmax(features[m]@h)!=top)
                    by_seed.append([top==g,np.argmax(features["bm25"])==g,np.argmax(features["maxsim"]@np.logaddexp(0,np.asarray(heads["maxsim_"+str(s)])))==g,
                                    changed("r2_shuffle"),changed("scrambled"),changed("lex_only"),changed("r2_rotate"),dom,
                                    len(d["a"][g])<=24,np.mean([len(a)<=24 for a in d["a"]]),np.mean([w in lang["true"] for w in q]),
                                    np.std(f[:,1:]@h[1:])/max(.001,np.std(f[:,0]*h[0]))])
                per_q.append(np.mean(by_seed,axis=0))
            date_stats[d["day"]].append(np.mean(per_q,axis=0))
    vals=np.mean([np.mean(v,axis=0) for v in date_stats.values()],axis=0)
    out={"utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"scope":"post-hoc A03 fit only, out-of-fold association features",
         "counts":dict(events),"fit_dates":len(days),"fit_documents":len(ds),"day_weighted":dict(zip(measures,vals.tolist()))}
    file=Path(__file__).parent/"fit_only.json"
    with file.open("x",encoding="utf8") as stream:json.dump(out,stream,indent=2)
    print(json.dumps(out),flush=True)
if __name__=="__main__":main()
