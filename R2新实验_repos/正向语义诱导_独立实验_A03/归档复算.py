"""Read-only numerical reproduction on A03 files; create desktop report and audit receipt."""
import collections,datetime,gzip,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"source"))
from collect import NearIndex,tokens
def load(p):
    with (ROOT/p).open(encoding="utf8") as f:return json.load(f)
def hh(p):
    h=hashlib.sha256()
    with (ROOT/p).open("rb") as f:
        while b:=f.read(262144):h.update(b)
    return h.hexdigest()
def lines(p):
    with (ROOT/p).open(encoding="utf8") as f:return [json.loads(l) for l in f]
def gj(p):
    with gzip.open(ROOT/p,"rt",encoding="utf8") as f:
        for l in f:yield json.loads(l)
def pct(v):return f"{v*100:.2f}%"
def pp(v):return f"{v*100:+.2f}"
def create(p,obj):
    with (ROOT/p).open("x",encoding="utf8") as f:json.dump(obj,f,ensure_ascii=False,indent=2)
def main():
    m=load("manifest.json")["files"];assert all(hh(p)==v for p,v in m.items())
    protocol=load("preanalysis_commitment.json");seal=load("checkpoint_seal.json")
    assert protocol["files"]==seal["code"]
    assert all(hh("checkpoints/"+p)==v for p,v in seal["weights"].items())
    results=load("results.json");gate=load("development_decision.json")
    assert gate["open_confirmation"]==results["splits"]["dev"]["passes_registered_gate"]
    assert set(p.name for p in (ROOT/"data").iterdir() if p.is_dir())=={"fit",*results["splits"]}
    seen_ids=set();prior_q=NearIndex();prior_a=NearIndex();audit={};counts={}
    for group in ("fit",*results["splits"]):
        r=load("acquisition/"+group+"_receipt.json");counts[group]=dict(dates=len(r["dates"]),**r["totals"])
        docs=lines("data/"+group+"/inputs.jsonl");ys=lines("data/"+group+"/labels.jsonl")
        ids={v for row in gj("acquisition/"+group+"_provenance.jsonl.gz") for v in row["all_source_ids"]}
        qs=[tokens(q) for d in docs for q in d["questions"]];aa=[tokens(a) for d in docs for a in d["nodes"]]
        hit={"ids":len(ids & seen_ids),"questions_exact_or_jaccard85":sum(prior_q.hit(q) for q in qs),
             "answers_exact_or_jaccard85":sum(prior_a.hit(a) for a in aa)}
        assert not any(hit.values());seen_ids.update(ids)
        for q in qs:prior_q.add(q)
        for a in aa:prior_a.add(a)
        audit[group]=hit
        if group=="fit":continue
        pred="predictions/"+group+".jsonl.gz";bl=load("predictions/"+group+"_prelabel_seal.json")
        assert bl["labels_unopened"] and bl["ranks_sha256"]==hh(pred) and bl["inputs_sha256"]==hh("data/"+group+"/inputs.jsonl")
        daily=collections.defaultdict(lambda:collections.defaultdict(list))
        for rec,doc,y in zip(gj(pred),docs,ys,strict=True):
            assert rec["id"]==doc["id"]==y["id"];n=len(doc["nodes"]);golds=y["gold"]
            for arm,each in rec["ranks"].items():
                triples=[]
                for ranks in each:
                    assert all(len(row)==n and len(set(row))==n and min(row)==0 and max(row)==n-1 for row in ranks)
                    at=[v.index(t)+1 for v,t in zip(ranks,golds,strict=True)]
                    triples.append((sum(a==1 for a in at)/len(at),sum(a<=3 for a in at)/len(at),sum(1/a for a in at)/len(at)))
                daily[arm][doc["day"]].append([sum(v[k] for v in triples)/len(triples) for k in range(3)])
        for arm,byday in daily.items():
            expected=results["splits"][group]["arms"][arm]
            for k,name in enumerate(("top1","recall3","mrr")):
                actual=sum(sum(v[k] for v in lr)/len(lr) for lr in byday.values())/len(byday)
                assert abs(actual-expected[name])<1e-12,(arm,name)
    names={"bm25":"全文 BM25","pool":"单向量池化","uniform_multi":"均匀多向量","maxsim":"条件化 MaxSim",
           "marginal":"只用成分边际","r2":"R2 共同窗口与边际","lex_only":"同构 R2，仅词面","scrambled":"同构 R2，错配语义表",
           "r2_rotate":"相同 R2，轮换成分权重","r2_shuffle":"相同 R2，错置窗口"}
    text=["# A03 独立实验报告","",
          "**"+("两个正式确认批均达标。" if results["both_confirmed"] else "开发门槛未过，本轮未采集确认批。" if not gate["open_confirmation"] else "正式确认未全部达标。")+"**",
          "","本轮在拟合数据中学习问题词项与答复词项的有向关联，再比较多个问题成分在同一答复窗口内的共同支持。控制中的单向量、均匀多向量与条件化 MaxSim 都可以使用真实对应关系学得的同一语义表。数值自检给出可以破除边际支配的例子并验证正偏导。该算例只证明公式有这种表达能力，实际定位效果见下表。",
          "","## 采集和核验","","| 划分 | 独立日期 | 日×部门文档 | 评估或拟合问题 | 候选节点总数 | 来源回答记录 |","|---|---:|---:|---:|---:|---:|"]
    for group,c in counts.items():text.append(f'| {group} | {c["dates"]} | {c["documents"]} | {c["questions"]} | {c["nodes"]} | {c["official_records"]} |')
    text+=["","样本由英国议会公开服务按答复日期直接采集，原始官方问题与答复的对应关系给出金标。每份文档由同日同部门所有合格答复组成，完整答复是一个证据节点。附件、转引、直接长串复制等过滤规则见已封存协议，记录了排除数。来源 ID、规范化问题和完整答复在各划分间去重，另复算了内容词五元组 Jaccard ≥0.85 的跨划分近重复。上述三类跨划分命中均为零。旧实验目录不参加采样、拟合、评分和此项复核。"]
    for group,rs in results["splits"].items():
        text+=["","## "+group+" 排名结果","","主指标先平均同文档的问题和种子，再平均同日文档，最终日期等权。","","| 方法 | Top‑1 | Recall@3 | MRR |","|---|---:|---:|---:|"]
        for arm,v in rs["arms"].items():text.append(f'| {names[arm]} | {pct(v["top1"])} | {pct(v["recall3"])} | {v["mrr"]:.4f} |')
        if not rs["arms"]:continue
        text+=["","| R2 减去对照 | Top‑1 差（百分点） | 按日期配对的 95% 区间（百分点） |","|---|---:|---:|"]
        for arm,v in rs["contrasts"].items():text.append(f'| {names[arm]} | {pp(v["points"])} | {pp(v["ci95"][0])} 至 {pp(v["ci95"][1])} |')
        text+=["","五个训练种子的 R2 Top‑1 分别为 "+"、".join(pct(v) for v in rs["arms"]["r2"]["top1_by_seed"].values())+"。每次都从自己的初值训练四个读出系数；五种子共享本轮拟合语料所估计的关联表，不能算五次独立采样。"]
    text+=["","## 证据边界","","任务检验问题能否指向官方对应的完整答复。官方对应关系不会自动保证答复每句话都支持问题的前提，也不能直接推广到全部自然语言文档。所有数据源与排除记录在 acquisition，检查点在 checkpoints，读标签前的排名封存散列和逐题排名在 predictions，按日期配对的详细结果在 results.json。","",
           f'桌面核验了远程清单中的 {len(m)} 个文件，并从完整逐题排名独立重算所有评分方法的 Top‑1、Recall@3 和 MRR。']
    with (ROOT/"实验报告.md").open("x",encoding="utf8") as f:f.write("\n".join(text)+"\n")
    create("desktop_verification.json",{"utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"remote_files":len(m),
         "recount_completed":True,"verified_overlap":audit,"report_sha256":hh("实验报告.md"),"verifier_sha256":hh("归档复算.py")})
    print("A03 verified",len(m),"files",counts)
if __name__=="__main__":main()
