"""Replay the recorded new corpus and independently tally archived ranks without retraining."""
import gzip,hashlib,json,random,sys
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"source"))
from corpus import make_doc,SPLITS
def load(path):return json.loads(path.read_text(encoding="utf8"))
def h(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run():
    manifest=load(ROOT/"manifest.json")["files"]
    assert all(h(ROOT/k)==v for k,v in manifest.items())
    golds={};counts={}
    for split in ("train","dev"):
        folder=ROOT/"data"/split;seed=int(load(folder/"generation.json")["os_seed"]);rng=random.Random(seed)
        n,size,sty=SPLITS[split]
        with (folder/"inputs.jsonl").open(encoding="utf8") as x,(folder/"labels.jsonl").open(encoding="utf8") as y:
            for i in range(n):
                doc,lab=make_doc(rng,split,i,size,sty);expected=json.loads(x.readline());truth=json.loads(y.readline())
                assert doc==expected and truth=={"id":doc["id"],"gold":lab}
                if split=="dev":golds[doc["id"]]=lab
            assert not x.readline() and not y.readline()
        counts[split]=n
    tallies={}
    with gzip.open(ROOT/"predictions/dev.jsonl.gz","rt",encoding="utf8") as f:
        for line in f:
            r=json.loads(line);key=r["arm"];res=tallies.setdefault(key,[0,0,0.,0,0])
            at=[ranking.index(y)+1 for ranking,y in zip(r["ranks"],golds[r["id"]])]
            res[0]+=sum(a==1 for a in at);res[1]+=sum(a<=3 for a in at);res[2]+=sum(1/a for a in at)
            res[3]+=int(all(a==1 for a in at));res[4]+=1
    reported=load(ROOT/"dev_result.json")["arms"];assert set(tallies)==set(reported)
    for arm,(hit,r3,rr,triple,nd) in tallies.items():
        assert nd==5*counts["dev"]
        calc=[hit/(3*nd),r3/(3*nd),rr/(3*nd),triple/nd]
        for k,v in zip(("top1","recall3","mrr","all_three"),calc):
            assert abs(reported[arm]["all"][k]-v)<1e-12
    result={"utc":datetime.now(timezone.utc).isoformat(),"regenerated_all_new_documents":counts,"tallied_arms":len(tallies),
            "rank_rows":sum(v[-1] for v in tallies.values()),"all_four_measures_each_arm_verified":True,"source_manifest_entries":len(manifest)}
    print(json.dumps(result,ensure_ascii=False))
    return result
if __name__=="__main__":
    result=run()
    if "--receipt" in sys.argv:
        with (ROOT/"independent_recount.json").open("x",encoding="utf8") as f:json.dump(result,f,indent=2)
