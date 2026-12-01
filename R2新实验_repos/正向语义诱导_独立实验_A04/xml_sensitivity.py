"""Recount the original development rankings after isolating the XML numbering issue."""
from pathlib import Path
import gzip
import hashlib
import json
import statistics

r=Path(__file__).resolve().parent
def obj(p):
    with p.open(encoding="utf8") as f:
        return json.load(f)
def gzrows(p):
    with gzip.open(p,"rt",encoding="utf8") as f:
        return [json.loads(line) for line in f]
def main():
    evidence=obj(r/"dev_witness_check.json")
    suspect=set(evidence["chapters_with_nonstandard_or_ambiguous_candidates"])
    prov=gzrows(r/"acquisition/dev_provenance.jsonl.gz")
    good={p["id"] for p in prov if p["chapter"] not in suspect}
    with (r/"data/dev/labels.jsonl").open(encoding="utf8") as f:
        gold={z["id"]:z["gold"] for z in map(json.loads,f)}
    official=obj(r/"results.json")["splits"]["dev"]
    seal=obj(r/"predictions/dev_before_labels.json")["rank_hashes"]
    recalculated={}
    for arm in official["arms"]:
        seeds=[]
        for seed in (79,193,283,409,521):
            fname=f"dev_{arm}_{seed}.jsonl.gz"
            path=r/"predictions"/fname
            assert hashlib.sha256(path.read_bytes()).hexdigest()==seal[fname]
            per_article=[]
            for row in gzrows(path):
                if row["id"] in good:
                    pos=[pred.index(g)+1 for pred,g in zip(row["rank"],gold[row["id"]],strict=True)]
                    per_article.append(statistics.mean(p==1 for p in pos))
            seeds.append(statistics.mean(per_article))
        recalculated[arm]=statistics.mean(seeds)
    delta={k:recalculated["r2"]-v for k,v in recalculated.items() if k!="r2"}
    out={"kind":"posthoc XML provenance sensitivity on archived rankings only","original_gate_changed":False,
         "excluded_chapters":sorted(suspect),"kept_articles":len(good),"kept_queries":sum(len(gold[d]) for d in good),
         "top1":recalculated,"r2_minus_control":delta}
    with (r/"xml_sensitivity.json").open("x",encoding="utf8") as f:
        json.dump(out,f,ensure_ascii=False,indent=2)
    print(len(good),out["kept_queries"],recalculated["r2"],recalculated["bm25"],delta["bm25"])
if __name__=="__main__":
    main()
