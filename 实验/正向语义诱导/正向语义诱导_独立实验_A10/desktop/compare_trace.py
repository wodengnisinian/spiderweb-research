"""Compare the three frozen inference environments at the changed node pairs."""
from pathlib import Path
from collections import Counter
from datetime import datetime,timezone
import gzip,json
import numpy as np

root=Path(__file__).resolve().parents[1]
dd=root/"desktop"
diff=json.loads((dd/"replay_differences.json").read_text(encoding="utf8"))["rankings"]
backends=("windows_cpu","linux_cpu","linux_gpu")
arrays={}
for backend in backends:
    with np.load(dd/("trace_"+backend+".npz"), allow_pickle=False) as f:
        arrays[backend]={k:f[k] for k in f.files}
assert all(set(v)==set(arrays["linux_gpu"]) for v in arrays.values())
needed={r["article"] for r in diff}
reference={}
for seed in sorted({r["seed"] for r in diff}):
    with gzip.open(root/"predictions/dev"/(str(seed)+".jsonl.gz"),"rt",encoding="utf8") as f:
        reference[seed]={e["id"]:e for line in f if (e:=json.loads(line))["id"] in needed}
def rank(v):
    return np.argsort(-v.round(6), kind="stable")
def max_abs(a,b):return float(np.max(np.abs(a.astype(np.float64)-b.astype(np.float64))))
records=[]
for d in diff:
    sd,art,m,q=(d[k] for k in ("seed","article","method","query"))
    key=f"{sd}_{art}_"
    k=key+m+str(q)
    saved=np.array(reference[sd][art]["order"][m][q])
    matches={h:bool(np.array_equal(rank(group[k]),saved)) for h,group in arrays.items()}
    mac={}
    for a,b in (("windows_cpu","linux_gpu"),("linux_cpu","linux_gpu"),("linux_cpu","windows_cpu")):
        aa,bb=arrays[a],arrays[b]
        mac[a+"__"+b]={
            "max_raw_window_response_delta_all_queries":max_abs(aa[key+"wraw"],bb[key+"wraw"]),
            "max_raw_block_response_delta_all_queries":max_abs(aa[key+"braw"],bb[key+"braw"]),
            "max_window_percentile_delta_all_queries":max_abs(aa[key+"wranks"],bb[key+"wranks"]),
            "max_block_percentile_delta_all_queries":max_abs(aa[key+"branks"],bb[key+"branks"]),
            "max_final_score_delta_this_query":max_abs(aa[k],bb[k])
        }
    records.append({"article":art,"method":m,"seed":sd,"query":q,"matches_seal":matches,"pairwise":mac})
summary={"utc":datetime.now(timezone.utc).isoformat(),
    "rows_selected_on_cross_device_disagreement":len(diff),
    "matching_registered_full_order":{b:sum(row["matches_seal"][b] for row in records) for b in backends},
    "pairwise_max_over_selected_rows":{pair:{k:max(r["pairwise"][pair][k] for r in records) for k in vals} for pair,vals in records[0]["pairwise"].items()},
    "rows":records}
assert summary["matching_registered_full_order"]["linux_gpu"]==len(diff)
assert summary["matching_registered_full_order"]["windows_cpu"]==0
with (dd/"trace_comparison.json").open("x",encoding="utf8") as f:json.dump(summary,f,indent=2)
print({k:v for k,v in summary.items() if k!="rows"})
