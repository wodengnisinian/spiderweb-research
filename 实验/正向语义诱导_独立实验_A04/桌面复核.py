"""Verify the A04 publication archive, original citation witnesses and all stored rankings."""
from pathlib import Path
import datetime,gzip,hashlib,json
import runpy
ROOT=Path(__file__).resolve().parent
SEEDS=(79,193,283,409,521)
def read(p):
    with (ROOT/p).open(encoding="utf8") as f:return json.load(f)
def rows(p):
    with (ROOT/p).open(encoding="utf8") as f:return [json.loads(l) for l in f]
def gzrows(p):
    with gzip.open(ROOT/p,"rt",encoding="utf8") as f:
        for l in f:yield json.loads(l)
def hx(p):
    h=hashlib.sha256()
    with (ROOT/p).open("rb") as f:
        while block:=f.read(262144):h.update(block)
    return h.hexdigest()
def recount(group,docs,labels,rs):
    seal=read("predictions/"+group+"_before_labels.json")
    assert seal["labels_unopened"] and seal["inputs_hash"]==hx("data/"+group+"/inputs.jsonl")
    assert seal["checkpoint_seal"]==hx("checkpoint_seal.json")
    for m,expect in rs["arms"].items():
        seedvals=[]
        for s in SEEDS:
            fname=f"{group}_{m}_{s}.jsonl.gz";p="predictions/"+fname
            assert seal["rank_hashes"][fname]==hx(p)
            docmetrics=[]
            for dd,y,pr in zip(docs,labels,gzrows(p),strict=True):
                assert dd["id"]==y["id"]==pr["id"];n=len(dd["nodes"]);at=[]
                for r,g,src in zip(pr["rank"],y["gold"],dd["source_mask"],strict=True):
                    assert len(r)==n-1 and set(r)==set(range(n))-{src};at.append(r.index(g)+1)
                docmetrics.append([sum(a==1 for a in at)/len(at),sum(a<=3 for a in at)/len(at),sum(1/a for a in at)/len(at)])
            seedvals.append([sum(d[k] for d in docmetrics)/len(docmetrics) for k in range(3)])
        for k,measure in enumerate(("top1","recall3","mrr")):assert abs(sum(s[k] for s in seedvals)/len(SEEDS)-expect[measure])<1.e-12
def pct(x):return f"{x*100:.2f}%"
def pts(x):return f"{x*100:+.2f}"
def main():
    manifest=read("manifest.json")["files"];assert all(hx(p)==v for p,v in manifest.items())
    pre=read("preanalysis_commitment.json")["files"];ck=read("checkpoint_seal.json");assert pre==ck["code"] and all(hx(p)==v for p,v in pre.items())
    assert all(hx("checkpoints/"+p)==v for p,v in ck["files"].items())
    d=read("results.json");gate=read("development_decision.json");assert gate["open_confirmation"]==d["splits"]["dev"]["passes"]
    seen={k:set() for k in ("chapter","section","body","question")};evidence={};counts={}
    for group in ("fit",*d["splits"]):
        docs=rows("data/"+group+"/inputs.jsonl");labels=rows("data/"+group+"/labels.jsonl");rc=read("acquisition/"+group+"_receipt.json")
        with gzip.open(ROOT/"acquisition"/(group+"_hashes.json.gz"),"rt",encoding="utf8") as f:prints=json.load(f)
        hits={k:len(set(prints[k]) & prev) for k,prev in seen.items()};assert not any(hits.values())
        for k,v in seen.items():v.update(prints[k])
        qualified=runpy.run_path(str(ROOT/"xml_witness_audit.py"),run_name="witness_verifier")["verify_split"]
        evidence[group]={"overlap":hits,**qualified(group,docs,labels,rc["sources"])}
        counts[group]=(len(rc["by_title"]),rc["documents"],rc["queries"],rc["sections"])
        if group!="fit" and docs:recount(group,docs,labels,d["splits"][group])
    names={"pool":"单向量池化","maxsim":"条件 MaxSim","uniform":"均匀局部 R2","additive":"只用一阶激活","r2":"端到端 R2",
           "lex_only":"去掉稠密词节点匹配","r2_no_pair":"相同 R2，关掉成对项","r2_swap_dense":"相同 R2，错配稠密问题表示","bm25":"全文 BM25"}
    status="两个确认批均达标。" if d["both_confirmed"] else "未达到开发门槛，未采集确认批。" if not gate["open_confirmation"] else "独立确认未全部达标。"
    text=["# A04 独立实验报告","",f"**{status}**","","任务要求根据去除引用标识的自然语言陈述，在同一章其他条文中定位原文实际指向的证据。官方 XML 中显式标注的引用目标独立于排序模型。查询的来源条文从所有方法的候选中同样遮住，其他候选不经过召回剪枝。只有规范正文及可核实的单一目标进入本轮。","",
          "## 语料与复核","","| 阶段 | 参与的编 | 章数 | 引证问题 | 条文节点 |","|---|---:|---:|---:|---:|"]
    for group,(nt,nd,nq,nn) in counts.items():text.append(f"| {group} | {nt} | {nd} | {nq} | {nn} |")
    text+=["","独立核查将每道题的来源条文及目标条文映射回原始 XML，在规范正文中复核了可见引文上下文和目标 href。各划分不共享编，已核对章与条文标识、规范化完整候选正文和完整问题的交集。训练、开发和确认使用独立原始编文件，不加载此前实验的文档、权重或预测。","",
           "原始材料来自美国众议院法律修订顾问办公室发布的 119-149 版本。各编官方压缩包的链接、散列及实际采用数目均在 acquisition 的阶段收据中。",
           "",
           "逐题核对了原章、完整源条文层级、同一段内所有目标 href，以及去除引用标识后问题的全部单词是否按原次序出现在同一原文段落。另按编和章核对了存在嵌套条文或重复编号的候选项。"]
    for group,check in evidence.items():
        text.append(f"{group} 共核对 {check['raw_citation_witnesses_verified']} 条原始引文，{check['candidate_nodes_verified']} 个候选。嵌套或非规范位置的候选 {check['nonstandard_nodes']} 个，同章重复编号 {check['same_chapter_id_collisions']} 个。{check['queries_with_nonstandard_source']} 道问题来自非规范层级，{check['queries_with_nonstandard_target']} 道指向非规范层级。含任一上述候选的章共涉及 {check['queries_in_these_chapters']} 道问题。冻结的原样本、训练和主结果均保留。")
    for g,rs in d["splits"].items():
        text+=["","## "+g+" 结果","","| 方法 | Top‑1 | Recall@3 | MRR |","|---|---:|---:|---:|"]
        for m,v in rs["arms"].items():text.append(f'| {names[m]} | {pct(v["top1"])} | {pct(v["recall3"])} | {v["mrr"]:.4f} |')
        if rs["arms"]:
            text+=["","| R2 减对照 | Top‑1 差（百分点） | 95% 配对区间（百分点） |","|---|---:|---:|"]
            for m,v in rs["paired"].items():text.append(f'| {names[m]} | {pts(v["delta"])} | {pts(v["ci95"][0])} 至 {pts(v["ci95"][1])} |')
            text+=["","R2 各种子 Top‑1 为 "+"、".join(pct(x) for x in rs["arms"]["r2"]["top1_seeds"].values())+"。置信区间按编分层、整章重采样，条件于列出的编及五个预注册种子。"]
    text+=["","## 解释与存档","","新 R2 让问题/条文局部表示接受全章监督，额外加入多个成分正响应之间的成对项。数学自检证明其导数为正，且可以区分一阶总响应相同但支持分配不同的节点。算法作用以盲评、竞争性对照和机制干预共同评估。一个领域的有向引用与通用长文档问答存在任务差异。","",
           f"在 {ck['device']} 上完成六臂 × 五种子，末轮检查点均保留。桌面核对远程清单 {len(manifest)} 项，并根据封存的逐题排名独立重算各臂的三个主辅指标。源码、协议、收据和逐轮恢复信息均保存在本轮独立目录。"]
    with (ROOT/"实验报告.md").open("x",encoding="utf8") as f:f.write("\n".join(text)+"\n")
    with (ROOT/"desktop_verification.json").open("x",encoding="utf8") as f:json.dump({"utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"files_verified":len(manifest),"evidence":evidence,"full_rank_metrics_reproduced":True,"report_sha256":hx("实验报告.md")},f,indent=2,ensure_ascii=False)
    print("reverified",len(manifest),"files",counts,flush=True)
if __name__=="__main__":main()
