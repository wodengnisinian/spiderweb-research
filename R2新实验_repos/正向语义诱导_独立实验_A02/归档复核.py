"""Verify the A02 archive after blinded scoring. It never reads another experiment."""
import csv
import hashlib
import json
import sys
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def rd(p):
    with (ROOT/p).open(encoding="utf8") as f:return json.load(f)
def hx(p):
    h=hashlib.sha256()
    with (ROOT/p).open("rb") as f:
        for b in iter(lambda:f.read(262144),b""):h.update(b)
    return h.hexdigest()
def save(name,x):
    with (ROOT/name).open("x",encoding="utf8") as f:json.dump(x,f,ensure_ascii=False,indent=2)
def pct(x):return f"{100*x:.2f}%"
def pp(x):return f"{100*x:+.2f}"
def verify():
    pre=rd("preanalysis_commitment.json");seal=rd("checkpoint_seal.json");sr=rd("scoring_registration.json")
    assert pre["files"]==seal["code"]==sr["files"]
    for section in (pre["files"],seal["weights"],seal["fit_data"]):
        assert all(hx(p)==v for p,v in section.items())
    assert not rd("score_access_audit.json")["denied"] and not rd("fit_access_audit.json")["denied"]
    receipts={};summaries={};past={"card":set(),"query":set(),"rfc":set()};overlap={}
    for group in ("fit","confirm_1","confirm_2"):
        summaries[group]=rd("acquisition/"+group+"_summary.json")
        prints=rd("acquisition/"+group+"_fingerprints.json")
        overlap[group]={k:len(set(prints[k]) & v) for k,v in past.items()}
        assert not any(overlap[group].values())
        for k,v in past.items():v.update(prints[k])
        if group!="fit" and summaries[group]["documents"]:
            receipts[group]=rd("predictions/"+group+"_before_labels.json")
            assert receipts[group]["predictions_sha256"]==hx("predictions/"+group+".jsonl.gz")
            assert receipts[group]["inputs_sha256"]==hx("data/"+group+"/inputs.jsonl") and receipts[group]["labels_were_unopened"]
    results=rd("results.json");names={"bm25":"全文 BM25","pool":"单向量池化","uniform_multi":"均匀多向量","weighted":"加权算术平均",
       "r2":"R2 平滑合取","lex_only_r2":"仅词面通道的同构 R2","r2_uniform":"相同 R2，权重置均匀","r2_swap":"相同 R2，分句权重错配"}
    text=["# A02 独立自然文档实验报告","",
          "**两批独立验收"+("均通过。" if results["both_pass"] else "未全部通过。")+"**",
          "","本轮使用首次为本项目独立采集的 RFC 正文和经核实的勘误。定位请求是自由文本勘误说明，目标是第三方标注的章节。建集时，只有原文片段也可在指定章节中核对的样本才入选。原文、改正文、章节号和答案均未用作模型输入。公开原始材料先前已经发表，前瞻性指本次抽样、划分、训练和一次性评分。",
          "","语料、词频表、上下文词向量、模型参数均在本轮独立取得。拟合前锁定参数、分组和比较方法，训练模型与采集进程分开。两个确认批先输出并散列完整排名，再允许评分进程读取标签。正式评分没有更换训练种子、重抽确认样本或调整阈值。",
          "","## 样本与独立性","","| 划分 | RFC 数 | 问题数 | 尝试获取的 RFC 数 |","|---|---:|---:|---:|"]
    for k,s in summaries.items():text.append(f'| {k} | {s["documents"]} | {s["questions"]} | {s["attempted"]} |')
    text+=["","相邻累计划分之间重复的 RFC 编号、规范化完整问题和规范化完整章节正文均为 0。该核查不覆盖任意长度的短语或跨章节近似改写。训练中每臂每种子 16 轮，独立训练五臂 × 五个种子，五臂均为 12 个监督排序参数。分布词向量仅由本轮拟合材料形成。"]
    for k,rs in results["batches"].items():
        text+=["","## "+k+" 的一次性结果","","该批通过预注册门槛。" if rs["gate"] else "该批未通过预注册门槛。"]
        if "arms" not in rs:continue
        text+=["","| 方法 | 文档平均 Top‑1 | Recall@3 | MRR |","|---|---:|---:|---:|"]
        for m in names:
            a=rs["arms"][m]
            text.append(f'| {names[m]} | {pct(a["top1"])} | {pct(a["recall3"])} | {a["mrr"]:.4f} |')
        text+=["","| R2 减去下列对照 | Top‑1 差（百分点） | 配对 95% 区间（百分点） |","|---|---:|---:|"]
        for m in ("bm25","pool","uniform_multi","r2_swap","weighted","lex_only_r2","r2_uniform"):
            v=rs["contrasts"][m]
            text.append(f'| {names[m]} | {pp(v["delta"])} | {pp(v["ci95"][0])} 至 {pp(v["ci95"][1])} |')
        text+=["","R2 各训练种子的 Top‑1 为 "+"、".join(str(seed)+" 对应 "+pct(v) for seed,v in rs["arms"]["r2"]["top1_by_seed"].items())+"。"]
    text+=["","## 解释边界","","差值先按同一 RFC 内各问题和各训练种子平均。95% 区间由 10,000 次按 RFC 配对重采样获得，条件于预先固定的五个训练种子。该任务衡量技术勘误说明能否指向对应章节，不涵盖通用自然语言问答、所有真实文档或完整语义响应场。R2 内部权重是否影响分数，与它能否独立超过同预算强对照，是两个不同的经验问题。纯词面消融还可检验分布式上下文向量提供了多少新增信息。",
          "","原始来源、勘误编号、核对章节、排除原因和数据指纹在 acquisition 目录。封存的模型和训练日志在 checkpoints、fit_logs.json。逐题排名和读标签前的预测散列在 predictions。统计指标保存在 results.json 和 metrics.csv。首次官方索引传输失败的事实保存在 acquisition/incident_01.md。"]
    with (ROOT/"实验报告.md").open("x",encoding="utf8") as f:f.write("\n".join(text)+"\n")
    save("overlap_and_integrity_audit.json",{"utc":datetime.now(timezone.utc).isoformat(),"overlap":overlap,"precommit_code_unchanged":True,
         "checkpoints_unchanged":True,"blind_prediction_seals_verified":list(receipts),"fit_documents":seal["fit_docs"]})
    files={p.relative_to(ROOT).as_posix():hx(p.relative_to(ROOT)) for p in sorted(ROOT.rglob("*")) if p.is_file() and p.name!="manifest.json"}
    save("manifest.json",{"files":files,"utc":datetime.now(timezone.utc).isoformat()})
    print("A02 archive verified",len(files),"files")
if __name__=="__main__":verify()
