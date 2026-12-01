"""Check archive identities and recorded model access using only receipts, never feeding prior data into a run."""
from collections import defaultdict
from datetime import datetime,timezone
import hashlib
import itertools
import json
from pathlib import Path,PurePosixPath
DIR=Path(__file__).resolve().parent
ROOT=DIR.parent
SOURCES={"A01":"本轮合成登记卡","A02":"官方核实 RFC 勘误","A03":"英国议会书面问题与答复","A04":"美国法典显式引用",
         "A05":"SQuAD v1.1 答案位置","A06":"MultiRC v2 明示两句证据，排除全部 Wiki 材料及 9/11 报告"}
def obj(p):
    with p.open(encoding="utf8") as f:return json.load(f)
def hx(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def main():
    rows={};unique=defaultdict(dict);bad=[]
    for n,source in SOURCES.items():
        r=ROOT/("正向语义诱导_独立实验_"+n);f=r/"manifest.json"
        assert f.is_file(),n
        ver=r/("overlap_and_integrity_audit.json" if n=="A02" else "desktop_verification.json")
        assert ver.is_file(),n
        manifest=obj(f)["files"]
        if n=="A01":access=["input_access_audit.json"]
        elif n=="A02":access=["fit_access_audit.json","score_access_audit.json"]
        else:access=sorted(p.relative_to(r).as_posix() for p in (r/"logs").glob("*_access.json"))
        assert access
        logs=[]
        for a in access:
            d=obj(r/a)
            paths=d.get("paths",d.get("opened",d.get("all_opened_files_before_manifest",[])))
            rejects=d.get("denied",d.get("rejected",d.get("blocked",[])))
            assert paths and not rejects and not d.get("external_research_files",[]),(n,a)
            for p in paths:
                q=PurePosixPath(p)
                if q.is_absolute() or ".." in q.parts or ":" in p or "qasper" in p.casefold() or "spiderweb_prospective" in p or "隔离_" in p:
                    bad.append((n,a,p))
            logs.append({"receipt":a,"paths_recorded":len(paths),"denied_events":len(rejects)})
        ins={p:v for p,v in manifest.items() if p.startswith("data/") and "input" in p.split("/")[-1].lower() and p.endswith(".jsonl")}
        weights={p:v for p,v in manifest.items() if p.startswith("checkpoints/") and (p.endswith((".npz",".pt"))
                 or (n=="A02" and p.endswith(".npy") and p.rsplit("_",1)[-1][:-4].isdigit())
                 or (n=="A03" and p in ("checkpoints/heads.json","checkpoints/association.json.gz")))}
        assert ins and weights,(n,len(ins),len(weights))
        unique["whole_input_tables"][n]=set(ins.values());unique["trained_state_files"][n]=set(weights.values())
        rows[n]={"source":source,"manifest_items":len(manifest),"manifest_sha256":hx(f),"independent_receipt_sha256":hx(ver),
                 "whole_input_tables":len(ins),"complete_weight_files":len(weights),"model_file_access":logs}
    matches={}
    for kind,byround in unique.items():
        matches[kind]={a+"__"+b:sorted(byround[a]&byround[b]) for a,b in itertools.combinations(SOURCES,2)}
    note={"utc":datetime.now(timezone.utc).isoformat(),"rounds":rows,"cross_round_sha256_matches":matches,
          "unexpected_research_paths_in_model_access_logs":bad,
          "scope":"Aggregate manifests and per-process access receipts only. No source datasets or checkpoint values are supplied to any other round. Whole-file fingerprints establish file identity, not semantic disjointness of every sentence in the world."}
    out=DIR/"六轮输入隔离核验.json"
    with out.open("x",encoding="utf8") as f:json.dump(note,f,indent=2,ensure_ascii=False)
    print("rounds",len(rows),"manifest_items",sum(v["manifest_items"] for v in rows.values()),"cross_round_shared_complete_files",sum(len(v) for x in matches.values() for v in x.values()),"unexpected_paths",len(bad))
if __name__=="__main__":main()
