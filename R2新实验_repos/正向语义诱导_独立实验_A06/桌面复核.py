"""Verify the raw human evidence sentences, independent work identities, and every A06 ranking."""
from collections import Counter,defaultdict
from datetime import datetime,timezone
import gzip
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import unicodedata
import zipfile
import numpy as np
R=Path(__file__).resolve().parent
SEEDS=(89,199,313,439,577)
CORE=("bm25","pool","maxsim","flat","mixture")
AUX=("noassign","lex_only","r2_collapse","r2_local_sigmoid","r2_donor")
NAMES={"bm25":"全文 BM25","pool":"池化","maxsim":"条件 MaxSim","flat":"均匀问题权重","mixture":"两个成分算术平均",
       "noassign":"移去无序分配训练","lex_only":"移除稠密匹配","r2":"正向并集 R2","r2_collapse":"同模型合并成分",
       "r2_local_sigmoid":"同模型逐句 sigmoid","r2_donor":"同模型错配稠密语义"}
MET=("complete_at_2","recall_at_2","any_top1","mrr_first","complete_at_3")
def obj(p):
    with (R/p).open(encoding="utf8") as f:return json.load(f)
def rows(p):
    op=gzip.open if str(p).endswith(".gz") else open
    with op(R/p,"rt",encoding="utf8") as f:return [json.loads(line) for line in f]
def sha(p):
    with (R/p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def norm(s):return " ".join(re.findall(r"[^\W_]+",unicodedata.normalize("NFKC",s).casefold()))
def h(s):return hashlib.sha256(s.encode("utf8")).hexdigest()
def close(a,b):assert np.allclose(a,b,atol=1.e-12,rtol=0),(a,b)

class NumberedSentences(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.bold=None;self.parts=[];self.numbers=[]
    def handle_starttag(self,tag,attrs):
        if tag=="b":self.bold=[]
        elif self.parts:self.parts[-1].append(" ")
    def handle_endtag(self,tag):
        if tag=="b" and self.bold is not None:
            display="".join(self.bold).strip()
            m=re.fullmatch(r"Sent\s+(\d+)\s*:",display,flags=re.I)
            if m:self.numbers.append(int(m[1]));self.parts.append([])
            elif self.parts:self.parts[-1].extend((" ",display," "))
            self.bold=None
        elif self.parts:self.parts[-1].append(" ")
    def handle_data(self,text):
        if self.bold is not None:self.bold.append(text)
        elif self.parts:self.parts[-1].append(text)
    def value(self):
        assert self.numbers==list(range(1,len(self.parts)+1))
        return [" ".join("".join(part).split()) for part in self.parts]

def independent_source_check(p,d):
    sid=p["source_id"].casefold().replace("\\","/")
    dom=d["domain"];key=p["work_key"]
    assert "wiki" not in sid and "sept" not in sid
    if dom=="cnn":assert "cnn" in sid and key.split("/")[-1] in sid and len(key.split("/")[-1])>=32
    elif dom=="wsj":assert re.search(r"wsj[_-]"+re.escape(key.split("/")[-1])+r"\b",sid)
    elif dom=="nyt":assert "nyt" in sid and key.startswith("nyt/")
    elif dom=="mctest":assert "mctest" in sid and key.split("/")[-1] in sid
    elif dom=="gutenberg":assert re.search(r"gutenberg[-_]"+re.escape(key.split("/")[-1])+r"(?!\d)",sid)
    elif dom=="science":assert re.search(r"science[-_]g"+key.split("grade")[-1]+r"(?!\d)",sid)
    else:assert dom in ("history","fiction","society") and key.startswith("work/")
    assert h(key)==d["work"]
    return "confirm_a" if dom in ("cnn","wsj") else "confirm_b" if dom in ("mctest","nyt") else (
           "fit" if dom=="science" or int(h("A06-sets-20261130\n"+key)[:16],16)%100<60 else "dev")

def check_witness(stage,docs,labs,archive,seen):
    prov=rows("acquisition/"+stage+"_provenance.jsonl.gz")
    own={k:set() for k in ("work","passage","question","id")}
    original=defaultdict(list)
    required=defaultdict(set)
    for p in prov:required[p["member"]].add(p["source_id"])
    # Only subjects of the completed experimental phase are surveyed from the release members.
    for member,ids in required.items():
        for rec in json.loads(archive.read(member))["data"]:
            if rec["id"] in ids:original[member,rec["id"]].append(rec["paragraph"])
    questions=0;sentences=0;duplicate_origin_ids=0
    for d,l,p in zip(docs,labs,prov,strict=True):
        assert d["id"]==l["id"]==p["id"] and independent_source_check(p,d)==stage
        perm=p["source_sentence_indices"];n=len(perm);assert sorted(perm)==list(range(n)) and 6<=n<=45
        matches=[]
        for source in original[(p["member"],p["source_id"])]:
            parser=NumberedSentences();parser.feed(source["text"]);parser.close();texts=parser.value()
            if len(texts)==n and [norm(texts[i]) for i in perm]==[norm(s) for s in d["sentences"]]:matches.append((source,texts))
        assert matches,(stage,p["source_id"])
        duplicate_origin_ids+=int(len(matches)>1)
        source,texts=matches[0]
        sg=h(" ".join(norm(s) for s in texts));assert sg not in own["passage"]
        assert "most young mammals including humans like to play" not in norm(" ".join(texts))
        own["passage"].add(sg);own["work"].add(d["work"]);sentences+=n
        byq=defaultdict(list)
        for q in source["questions"]:byq[q["idx"]].append(q)
        for q,g,i in zip(d["queries"],l["gold"],p["official_question_indices"],strict=True):
            options=[k for k in byq[i] if k["question"]==q and k["multisent"] is True]
            certified=sorted(perm[x] for x in g)
            assert len(set(certified))==2 and any(sorted(set(v["sentences_used"]))==certified for v in options)
            assert h(norm(q)) not in own["question"]
            own["question"].add(h(norm(q)));own["id"].add(h(p["member"]+"/"+p["source_id"]+"/"+str(i)))
            questions+=1
    legacy=obj("acquisition/"+stage+"_signatures.json")
    overlap={k:len(own[k]&seen[k]) for k in own}
    assert not any(overlap.values())
    for k in own:
        assert own[k]==set(legacy[k]);seen[k].update(own[k])
    return {"works":len(own["work"]),"passages":len(docs),"questions":questions,"sentences":sentences,
            "official_sentence_indices_checked":2*questions,"same_origin_ids_with_duplicate_equal_text":duplicate_origin_ids,"cross_stage_overlap":overlap}

def ci(v):
    rng=np.random.default_rng(918087)
    means=[]
    for _ in range(40):
        ids=rng.integers(len(v),size=(250,len(v)));means.extend(v[ids].mean(axis=1))
    return np.quantile(means,[.025,.975])
def verify_metric(stage,docs,labs,observed,known):
    seal=obj("predictions/"+stage+"_before_labels.json")
    assert seal["labels_unopened"] and seal["inputs"]==sha("data/"+stage+"/inputs.jsonl") and seal["checkpoint_sha256"]==sha("checkpoint_seal.json")
    works=sorted({d["work"] for d in docs})
    wd={d["work"]:d["domain"] for d in docs}
    mask=[np.array([" ".join(norm(q).split()[:4]) not in known for q in d["queries"]]) for d in docs]
    full={};new={};nrank=0
    for method in NAMES:
        all_seeds=[];new_seeds=[]
        for seed in SEEDS:
            fname=f"{stage}_{method}_{seed}.jsonl.gz";path="predictions/"+fname
            assert sha(path)==seal["predictions"][fname]
            docscore=defaultdict(list);novel=defaultdict(list)
            for d,l,raw,nov in zip(docs,labs,rows(path),mask,strict=True):
                assert raw["id"]==l["id"]==d["id"]
                a=[]
                for row,gold in zip(raw["rank"],l["gold"],strict=True):
                    assert sorted(row)==list(range(len(d["sentences"])))
                    hit2=len(set(row[:2]).intersection(gold));first=min(row.index(j)+1 for j in gold)
                    a.append((hit2==2,hit2*.5,first==1,1./first,set(gold).issubset(row[:3])))
                ar=np.asarray(a,dtype=float);nrank+=len(a)
                docscore[d["work"]].append(ar.mean(0))
                if nov.any():novel[d["work"]].append(float(ar[nov,0].mean()))
            all_seeds.append([np.mean(docscore[w],axis=0) for w in works])
            new_seeds.append([np.mean(novel[w]) if novel[w] else np.nan for w in works])
        t=np.asarray(all_seeds);full[method]=t[:,:,0];new[method]=np.asarray(new_seeds)
        for i,k in enumerate(MET):close(t[:,:,i].mean(),observed["arms"][method][k])
        close(t[:,:,0].mean(1),[observed["arms"][method]["seed_complete"][str(s)] for s in SEEDS])
        for domain,v in observed["arms"][method]["domain_complete"].items():
            close(t[:,[wd[w]==domain for w in works],0].mean(),v)
    diffs={}
    for method in set(NAMES)-{"r2"}:
        delta=full["r2"]-full[method];bounds=ci(delta.mean(0))
        expect=observed["paired"][method]
        close(delta.mean(),expect["delta"]);close(delta.mean(1),expect["seed"]);close(bounds,expect["ci95"])
        diffs[method]=(float(delta.mean()),float(min(delta.mean(1))),float(bounds[0]))
    valid=np.isfinite(new["r2"][0]);cnt=(int(valid.sum()),int(sum(m.sum() for m in mask)))
    assert cnt==(observed["unseen_openings"]["works"],observed["unseen_openings"]["questions"])
    for method in NAMES:
        if cnt[0]:close(new[method][:,valid].mean(),observed["unseen_openings"]["complete_at_2"][method])
    resource=observed["resources"];budget=resource["fit_seconds"]<=2100 and resource["peak_gib"]<=12
    enough=len(works)>=35 and sum(len(d["queries"]) for d in docs)>=250
    if stage=="dev":
        passed=all(diffs[m][0]>.03 for m in CORE) and all(diffs[m][0]>0 for m in AUX)
    else:
        passed=(all(diffs[m][0]>=.03 and min(diffs[m][1:])>0 for m in CORE) and all(diffs[m][2]>0 for m in AUX)
                and cnt[0]>=12 and cnt[1]>=80 and new["r2"][:,valid].mean()>new["maxsim"][:,valid].mean())
    assert observed["passes"]==bool(budget and enough and passed)
    return {"verified_rankings":nrank,"all_five_metrics_reproduced":True,"primary_CIs_reproduced":True,"decision_reproduced":True}

def main():
    mf=obj("manifest.json")["files"];assert all(sha(p)==v for p,v in mf.items())
    ck=obj("checkpoint_seal.json");lock=obj("preanalysis_commitment.json")
    assert all(sha(p)==h for p,h in lock["files"].items()) and ck["lock"]==sha("preanalysis_commitment.json")
    assert all(sha("checkpoints/"+k)==s for k,s in ck["files"].items())
    rs=obj("results.json");gd=obj("development_decision.json")
    assert gd["dev_sha"]==sha("logs/dev_result.json") and gd["seal"]==sha("checkpoint_seal.json") and gd["open_confirmation"]==rs["stages"]["dev"]["passes"]
    if not gd["open_confirmation"]:assert not any("confirm_" in x for x in mf)
    seen={k:set() for k in ("work","passage","question","id")};checked={}
    known=set(obj("checkpoints/openers.json"))
    with zipfile.ZipFile(R/"acquisition/raw/mutlirc-v2.zip") as arc:
        assert sha("acquisition/raw/mutlirc-v2.zip")==lock["official_raw_sha256"]
        for stage in ("fit",*rs["stages"]):
            d=rows("data/"+stage+"/inputs.jsonl");l=rows("data/"+stage+"/labels.jsonl");receipt=obj("acquisition/"+stage+"_receipt.json")
            assert all(sha("data/"+stage+"/"+k+".jsonl")==receipt[k+"_sha256"] for k in ("inputs","labels"))
            c=check_witness(stage,d,l,arc,seen)
            assert all(c[k]==v for k,v in receipt["counts"].items());checked[stage]=c
            a=obj("logs/"+stage+"_access.json");assert not a["rejected"]
            assert all(not p.startswith("acquisition/") and (not p.startswith("data/") or p.startswith("data/"+stage+"/")) for p in a["opened"])
            if stage=="fit":assert known=={" ".join(norm(q).split()[:4]) for x in d for q in x["queries"]}
            elif d:c.update(verify_metric(stage,d,l,rs["stages"][stage],known))
    full=bool(gd["open_confirmation"] and all(rs["stages"][k]["passes"] for k in ("confirm_a","confirm_b")))
    assert full==rs["both_confirmed"]
    statement="两个确认来源均通过。" if full else "未达到开发门槛，两个独立确认批均未构建。" if not gd["open_confirmation"] else "两个确认来源未全部通过。"
    txt=["# A06 双证据集合定位实验报告","",f"**{statement}**","","任务是根据原问题从整段全部候选句中同时找出作者标记的两句证据。分数统计先在每篇中平均，再在同一原作内聚合，以原作为独立统计单位。","","| 阶段 | 原作 | 篇段 | 问题 | 候选句 | 核对原始证据索引 |","|---|---:|---:|---:|---:|---:|"]
    for k,c in checked.items():txt.append(f"| {k} | {c['works']} | {c['passages']} | {c['questions']} | {c['sentences']} | {c['official_sentence_indices_checked']} |")
    txt+=["","独立 HTML 解析器将打乱的候选句追溯到作者的显示编号。每一道入组问题均能对应到原问题、作者的多句验证标记和两个零起点的证据索引。分组间的原作标识、规范化篇段、规范化问题及原题标识均无交集。模型没有得到答案选项或句序。"]
    for stage,summary in rs["stages"].items():
        txt+=["","## "+stage+" 结果","","| 方法 | 前二找全 | Recall@2 | 首位任一金句 | 首金句 MRR | 前三找全 |","|---|---:|---:|---:|---:|---:|"]
        for k in NAMES:
            if k not in summary["arms"]:continue
            v=summary["arms"][k];txt.append(f"| {NAMES[k]} | {v[MET[0]]:.2%} | {v[MET[1]]:.2%} | {v[MET[2]]:.2%} | {v[MET[3]]:.4f} | {v[MET[4]]:.2%} |")
        txt+=["","| R2 减对照 | 前二找全率的差（百分点） | 95% 原作配对区间（百分点） |","|---|---:|---:|"]
        for k in (*CORE,*AUX):
            if "paired" not in summary:continue
            v=summary["paired"][k];txt.append(f"| {NAMES[k]} | {v['delta']*100:+.2f} | {100*v['ci95'][0]:+.2f} 至 {100*v['ci95'][1]:+.2f} |")
        txt+=["",f"本批预注册的样本量条件为 {summary['enough']}。确认门槛还要求竞争性优势和干预结果同时成立。各来源与未见问题开头的得分均列于 results.json。"]
    txt+=["","## 公式、成本与解释","","两个问题成分分别产生覆盖全文的概率分布，句子分数取两种正响应的并集。训练使用两种证据—成分分配之和，监督与输入都不需要指定人工成分标签。该公式的正偏导、候选置换等变性、无序金标交换不变性及数值样例均已核对。","",
          f"正式训练用时 {ck['fit_seconds']:.1f} 秒，训练阶段峰值分配显存 {ck['peak_gib']:.3f} GiB，保留七个学习方法、五个种子的末轮训练状态。桌面交叉核对 {len(mf)} 个文件以及全部已完成阶段的原始证据与盲评排名。","",
          "人工作者标记的是答题时使用的句子集合，可能还存在其他合理证据。只抽取有两句明确标注的问题，结论范围限于此任务。额外误差分析不得变更这次判定。"]
    with (R/"实验报告.md").open("x",encoding="utf8") as f:f.write("\n".join(txt)+"\n")
    with (R/"desktop_verification.json").open("x",encoding="utf8") as f:
        json.dump({"utc":datetime.now(timezone.utc).isoformat(),"files_verified":len(mf),"evidence":checked,"both_confirmed":full,"report_sha256":sha("实验报告.md")},f,ensure_ascii=False,indent=2)
    print("verified",len(mf),{g:(c["works"],c["passages"],c["questions"]) for g,c in checked.items()})
if __name__=="__main__":main()
