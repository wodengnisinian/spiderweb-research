"""Independent local verification of official answer provenance, whole-document ranks and gates."""
from collections import defaultdict
from datetime import datetime,timezone
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import unicodedata
import numpy as np

R=Path(__file__).resolve().parent
SEEDS=(83,197,311,433,569)
CORE=("bm25","pool","maxsim","uniform")
OTHER=("mean","lex_only","r2_no_balance","r2_shift_windows","r2_donor_dense")
LABELS={"bm25":"全文 BM25","pool":"池化匹配","maxsim":"条件 MaxSim","uniform":"均匀 R2","mean":"均值读出",
        "lex_only":"去除稠密匹配","r2":"局部共同响应 R2","r2_no_balance":"同模型关闭软最小值",
        "r2_shift_windows":"同模型错开窗口","r2_donor_dense":"同模型错配问题向量"}
def read(p):
    with (R/p).open(encoding="utf8") as f:
        return json.load(f)
def lines(p):
    op=gzip.open if str(p).endswith(".gz") else open
    with op(R/p,"rt",encoding="utf8") as f:
        return [json.loads(line) for line in f]
def hx(p):
    with (R/p).open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()
def tokens(s):
    return re.findall(r"[^\W_]+",unicodedata.normalize("NFKC",s).casefold())
def wordhash(s):
    return hashlib.sha256(s.encode("utf8")).hexdigest()
def gram(words):
    if len(words)<12:
        return frozenset()
    return frozenset(int.from_bytes(hashlib.blake2b(" ".join(words[i:i+5]).encode("utf8"),digest_size=8).digest(),"big")
                     for i in range(len(words)-4))
def eq(a,b):
    assert np.allclose(a,b,atol=1.e-12,rtol=0), (a,b)
def prefix(q):
    # Model feature strictly uses token boundaries of the original string, with NFKC per token.
    return " ".join(unicodedata.normalize("NFKC",w).casefold() for w in re.findall(r"[^\W_]+",q)[:4])

def provenance(stage,docs,labs,raw,all_seen):
    prov=lines("acquisition/"+stage+"_provenance.jsonl.gz")
    sig=lines("acquisition/"+stage+"_fingerprints.jsonl.gz")
    wanted={p["title"] for p in prov}
    articles={a["title"]:a for a in raw["data"] if a["title"] in wanted}
    assert len(articles)==len(wanted)==len(docs)
    new={k:set() for k in ("title","paragraph","question","question_id")}
    gs=[]
    answers=queries=paragraphs=0
    for d,l,p,h in zip(docs,labs,prov,sig,strict=True):
        title=p["title"]
        code=wordhash("A05-squad-20261130-01\n"+" ".join(tokens(title)))
        assert code==d["id"]==l["id"]==p["id"]
        division=int(code[:16],16)%100
        if stage!="confirm_b":
            assert stage==("fit" if division<66 else "dev" if division<83 else "confirm_a")
        source=articles[title]["paragraphs"]
        indices=p["paragraph_indices"]
        assert sorted(indices)==list(range(len(source))) and 8<=len(source)<=180
        assert d["paragraphs"]==[source[i]["context"] for i in indices]
        nested={qa["id"]:(j,qa) for j,para in enumerate(source) for qa in para["qas"]}
        w=[tokens(e["context"]) for e in source]
        ph=[wordhash(" ".join(k)) for k in w]
        sh=[gram(k) for k in w]
        assert list(map(frozenset,h["gram"]))==sh and h["paragraph"]==ph and h["title"]==[code]
        assert p["question_ids"]==h["question_id"] and 8<=len(d["queries"])<=32
        content=[" "+" ".join(ws)+" " for ws in w]
        qhash=[]
        for q,g,spans,qid in zip(d["queries"],l["gold"],l["answer_ranges"],p["question_ids"],strict=True):
            j,qa=nested[qid]
            assert indices[g]==j and qa["question"]==q
            expected=set()
            for ans in qa["answers"]:
                t=ans["text"];s=ans["answer_start"]
                assert t==source[j]["context"][s:s+len(t)]
                expected.add((s,s+len(t)))
                value=" "+" ".join(tokens(t))+" "
                assert value.strip() and all(value not in other for idx,other in enumerate(content) if idx!=j)
                answers+=1
            assert sorted(expected)==[tuple(k) for k in spans]
            qhash.append(wordhash(" ".join(tokens(q))))
            queries+=1
        assert h["question"]==qhash
        for key,vals in (("title",[code]),("question",qhash),("question_id",p["question_ids"]),("paragraph",ph)):
            assert len(set(vals))==len(vals) and not(set(vals)&new[key])
            assert not(set(vals)&all_seen[key]),(stage,key)
            new[key].update(vals)
        gs.extend(x for x in sh if x)
        paragraphs+=len(source)
    counts={"articles":len(docs),"queries":queries,"paragraphs":paragraphs,"official_answer_offsets_checked":answers,
            "cross_split_near_paragraph_pairs":0,"cross_split_exact_overlap":{k:0 for k in new}}
    # AllPairs exact prefix filter with an identical total order of five-word shingles for both sets.
    older=all_seen["gram"]
    idx=defaultdict(list)
    for j,ss in enumerate(older):
        take=len(ss)-(85*len(ss)+99)//100+1
        for bit in sorted(ss)[:take]:
            idx[bit].append(j)
    for ss in gs:
        take=len(ss)-(85*len(ss)+99)//100+1
        candidates={j for bit in sorted(ss)[:take] for j in idx.get(bit,())}
        for j in candidates:
            other=older[j]
            if 100*min(len(ss),len(other)) < 85*max(len(ss),len(other)):
                continue
            union=len(ss|other)
            assert 100*len(ss&other)<85*union,(stage,"cross-split near paragraph")
    for key in new:
        all_seen[key].update(new[key])
    all_seen["gram"].extend(gs)
    return counts

def ci(values,group):
    rng=np.random.default_rng(831527)
    n=len(values)
    sorted_groups=[values[group==s] for s in sorted(set(group))]
    acc=[]
    for _ in range(40):
        block=np.zeros(250,dtype=float)
        for arr in sorted_groups:
            ix=rng.integers(len(arr),size=(250,len(arr)))
            block+=np.sum(arr[ix],axis=1)
        acc.extend(block/n)
    return np.quantile(acc,[.025,.975])

def rerank(stage,docs,labs,known,result,cksum):
    seal=read("predictions/"+stage+"_before_labels.json")
    assert seal["inputs_sha256"]==hx("data/"+stage+"/inputs.jsonl") and seal["checkpoint_seal_sha256"]==cksum and seal["labels_unopened"]
    methods=set(result["arms"])
    assert methods==set(LABELS)
    groups=np.array([int(len(d["paragraphs"])>=25) for d in docs])
    is_new=[np.array([prefix(q) not in known for q in d["queries"]]) for d in docs]
    primary={}
    subset={}
    rank_rows=0
    for arm in methods:
        scores=[]
        novel=[]
        for seed in SEEDS:
            name=f"{stage}_{arm}_{seed}.jsonl.gz"
            assert hx("predictions/"+name)==seal["rank_sha256"][name]
            sr=[]
            sub=[]
            for d,l,x,mask in zip(docs,labs,lines("predictions/"+name),is_new,strict=True):
                assert d["id"]==l["id"]==x["id"]
                n=len(d["paragraphs"])
                pos=[]
                for row,g in zip(x["rank"],l["gold"],strict=True):
                    assert sorted(row)==list(range(n))
                    pos.append(row.index(g)+1)
                a=np.array(pos)
                sr.append([np.mean(a==1),np.mean(a<=3),np.mean(1./a)])
                sub.append(np.mean(a[mask]==1) if mask.any() else np.nan)
                rank_rows+=len(pos)
            scores.append(sr)
            novel.append(sub)
        arr=np.asarray(scores)
        for i,key in enumerate(("top1","recall3","mrr")):
            eq(arr[:,:,i].mean(),result["arms"][arm][key])
        eq(arr[:,:,0].mean(1),[result["arms"][arm]["top1_seed"][str(s)] for s in SEEDS])
        primary[arm]=arr[:,:,0]
        subset[arm]=np.asarray(novel)
    paired={}
    for arm in methods-{"r2"}:
        v=primary["r2"]-primary[arm]
        bounds=ci(v.mean(0),groups)
        eq(v.mean(),result["paired"][arm]["delta"])
        eq(v.mean(1),result["paired"][arm]["per_seed"])
        eq(bounds,result["paired"][arm]["ci95"])
        paired[arm]=(float(v.mean()),float(min(v.mean(1))),float(bounds[0]))
    present=np.isfinite(subset["r2"][0])
    novelty={m:float((subset["r2"][:,present]-subset[m][:,present]).mean()) for m in ("maxsim","uniform")} if present.any() else {}
    counts=(int(present.sum()),int(sum(mask.sum() for mask in is_new)))
    assert counts==(result["subgroups"]["novel"]["articles"],result["subgroups"]["novel"]["queries"])
    for arm,v in novelty.items():
        eq(v,result["subgroups"]["novel"]["r2_delta"][arm]["delta"])
    info=result["resources"]
    eq(info["r2_query_ms"],np.median(info["timing_ms_per_query"]["r2"]))
    eq(info["r2_over_maxsim_latency"],np.median(np.array(info["timing_ms_per_query"]["r2"])/np.array(info["timing_ms_per_query"]["maxsim"])))
    budget=info["fit_seconds"]<=3600 and info["peak_gib"]<=32 and info["r2_query_ms"]<=100 and info["r2_over_maxsim_latency"]<=10
    enough=len(docs)>=35 and sum(len(d["queries"]) for d in docs)>=500
    if stage=="dev":
        ok=all(paired[m][0]>.03 for m in CORE) and all(paired[m][0]>0 for m in OTHER)
    else:
        ok=(all(paired[m][0]>=.03 and min(paired[m][1:])>0 for m in CORE)
            and all(paired[m][2]>0 for m in OTHER)
            and counts[0]>=12 and counts[1]>=100 and all(novelty[m]>0 for m in ("maxsim","uniform")))
    assert bool(ok and enough and budget)==result["passes"]
    return {"individual_rankings_checked":rank_rows,"primary_and_auxiliary_metrics_reproduced":True,"all_primary_CIs_reproduced":True,
            "decision_reproduced":True,"novel_opening_articles_and_queries":counts}

def main():
    manifest=read("manifest.json")["files"]
    for p,h in manifest.items():
        assert hx(p)==h,p
    reg=read("preanalysis_commitment.json")["files"]
    assert all(hx(p)==h for p,h in reg.items())
    seal=read("checkpoint_seal.json")
    assert seal["commitment"]==hx("preanalysis_commitment.json")
    assert all(hx("checkpoints/"+p)==s for p,s in seal["files"].items())
    result=read("results.json")
    gate=read("development_decision.json")
    assert gate["checkpoint_sha256"]==hx("checkpoint_seal.json") and gate["dev_result_sha256"]==hx("logs/dev_result.json")
    assert gate["open_confirmation"]==result["stages"]["dev"]["passes"]
    if not gate["open_confirmation"]:
        assert set(result["stages"])=={"dev"} and not any("confirm_" in p for p in manifest)
        assert not (R/"acquisition/raw/dev-v1.1.json").exists()
    seen={k:set() for k in ("title","paragraph","question","question_id")}
    seen["gram"]=[]
    audit={}
    packname=None
    raw=None
    known=set(read("checkpoints/fit_question_openers.json"))
    for stage in ("fit",*result["stages"]):
        docs=lines("data/"+stage+"/inputs.jsonl")
        labs=lines("data/"+stage+"/labels.jsonl")
        rc=read("acquisition/"+stage+"_receipt.json")
        assert rc["inputs_sha256"]==hx("data/"+stage+"/inputs.jsonl") and rc["labels_sha256"]==hx("data/"+stage+"/labels.jsonl")
        kind="dev" if stage=="confirm_b" else "train"
        file=f"acquisition/raw/{kind}-v1.1.json"
        assert hx(file)==rc["official"]["sha256"] and rc["official"]["url"].endswith(f"/dataset/{kind}-v1.1.json")
        if file!=packname:
            raw=read(file)
            packname=file
        a=provenance(stage,docs,labs,raw,seen)
        assert all(a[k]==v for k,v in rc["counts"].items())
        access=read("logs/"+stage+"_access.json")
        assert not access["denied"] and not any(p.startswith("acquisition/") for p in access["opened"])
        assert all(p.split("/")[1]==stage for p in access["opened"] if p.startswith("data/"))
        if stage=="fit":
            assert known=={prefix(q) for d in docs for q in d["queries"]}
        else:
            a.update(rerank(stage,docs,labs,known,result["stages"][stage],hx("checkpoint_seal.json")))
        audit[stage]=a
    final=bool(gate["open_confirmation"] and all(result["stages"][k]["passes"] for k in ("confirm_a","confirm_b")))
    assert final==result["both_confirmed"]
    statement=("两个独立确认批均通过预注册判据。" if final else "未达到开发门槛，两个确认批均未构建。" if not gate["open_confirmation"] else "两个独立确认批未全部通过预注册判据。")
    report=["# A05 独立实验报告","","**"+statement+"**","",
            "这轮检验同一段落内多个问题成分是否在同一处得到支持。模型在每个自然问题对应文章的全部已发布段落上排序。证据金标由人工问题及其答案的原始字符位置确定。所有学习方法在训练时均得到相同的段落和答案窗口监督。","","## 材料与来源核验","",
            "| 阶段 | 文章 | 问题 | 候选段落 | 核对人工答案位置 |","|---|---:|---:|---:|---:|"]
    for k,a in audit.items():
        report.append(f"| {k} | {a['articles']} | {a['queries']} | {a['paragraphs']} | {a['official_answer_offsets_checked']} |")
    report+=["","按原始文章逐项交叉核对问题、段落编排、答案正文与偏移。纳入的每种答案写法都只在本段出现。跨划分的标题、问题 ID、完整规范化问题与段落均无交集。独立重算也没有发现五词片段 Jaccard 达到 0.85 的跨划分段落对。作者训练包是包含多个文章划分的单个发行文件，仅采集器读取原包，模型各阶段的访问凭证在 logs 下。数据源与许可见本目录来源说明。"]
    for stage,rs in result["stages"].items():
        report+=["","## "+stage+" 盲评","","| 方法 | Top‑1 | Recall@3 | MRR |","|---|---:|---:|---:|"]
        for m in LABELS:
            v=rs["arms"][m]
            report.append(f'| {LABELS[m]} | {v["top1"]:.2%} | {v["recall3"]:.2%} | {v["mrr"]:.4f} |')
        report+=["","| R2 与对照的差 | Top‑1 差（百分点） | 95% 整篇配对区间（百分点） |","|---|---:|---:|"]
        for m in (*CORE,*OTHER):
            v=rs["paired"][m]
            report.append(f'| {LABELS[m]} | {100*v["delta"]:+.2f} | {100*v["ci95"][0]:+.2f} 至 {100*v["ci95"][1]:+.2f} |')
        r=rs["resources"]
        sub=rs["subgroups"]["novel"]
        report+=["",f"五种子 R2 首位命中率分别为 "+ "、".join(f'{rs["arms"]["r2"]["top1_seed"][str(s)]:.2%}' for s in SEEDS)+"。",
                 f"未见四词开头子组覆盖 {sub['articles']} 篇、{sub['queries']} 问。子组成绩和 BM25 首位错误子组的逐项差异均存于 results.json。",
                 f"训练历时 {r['fit_seconds']:.1f} 秒，训练及本批评估记录的峰值显存为 {r['peak_gib']:.3f} GiB。R2 前向计算每问中位数 {r['r2_query_ms']:.4f} ms，与同输入条件 MaxSim 的耗时比为 {r['r2_over_maxsim_latency']:.2f}。"]
    report+=["","## 解释与边界","","共有三个成分，模型将它们在同一窗口上的有界响应作加权均值与软最小值的凸组合。对各成分同时增加相同强度只会带来等量变化。相应的导数、共同窗口辨别样例、同种子初始化和重载检查见预检收据。","",
             "人工问题是在看到段落时写成的。所评估的候选范围为作者在该文章条目下发布的全部段落。答案文字具有唯一出处仍可能允许读者从别处推断。新的问题开头只覆盖措辞泛化的一方面。任务上的竞争优势与机制干预各自按预注册规则判定。","",
             f"桌面完整核对 {len(manifest)} 项远程清单。用冻结的逐题排名独立重算五种子的 Top‑1、Recall@3、MRR、各项主差值、整篇 Bootstrap 区间、未见开头子组差值和判据。全部复核不参与拟合。"]
    with (R/"实验报告.md").open("x",encoding="utf8") as f:
        f.write("\n".join(report)+"\n")
    with (R/"desktop_verification.json").open("x",encoding="utf8") as f:
        json.dump({"utc":datetime.now(timezone.utc).isoformat(),"files_verified":len(manifest),"evidence":audit,
                   "both_confirmed":final,"report_sha256":hx("实验报告.md")},f,ensure_ascii=False,indent=2)
    print("verified",len(manifest),{k:(a["articles"],a["queries"]) for k,a in audit.items()},flush=True)
if __name__=="__main__":
    main()
