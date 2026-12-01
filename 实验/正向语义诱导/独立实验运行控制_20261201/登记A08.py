from pathlib import Path
from hashlib import sha256
import csv
import datetime
import io
import json
import os
import shutil

ctl=Path(__file__).resolve().parent
repo=ctl.parent
rounddir=repo/"正向语义诱导_独立实验_A08"
def rd(p):
    return json.loads(p.read_text(encoding="utf8"))
def sha(p):
    return sha256(p.read_bytes()).hexdigest()
def replace(p,s,enc="utf8"):
    tmp=p.with_name(p.name+".A08.writing")
    tmp.write_text(s,encoding=enc)
    os.replace(tmp,p)
old=rd(ctl/"A07索引收据.json")["A07_updated_index"]
assert all(sha(repo/n)==v for n,v in old.items())
saved=ctl/"A07封存索引"
saved.mkdir(exist_ok=False)
for n in old:
    shutil.copy2(repo/n,saved/n)
x=rd(rounddir/"results/dev.json")
ck=rd(rounddir/"weights/freeze.json")
a=rd(rounddir/"desktop_verification.json")
assert not x["gate"]["pass"] and a["metric_replay"]["dev"]["rankings"]==28000
met=x["subsets"]["all"]["metrics"]
state=rd(repo/"research_state.json")
state.update({"updated_beijing":datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
    "current_round":"A08","state":"A08 开发未通过，研究目标继续","in_progress":[],"active_formula":"A08 问题成分对段内位置的单射正向聚合",
    "next":"以原生的多轮问题成分探测正向条件化，同时检验优化系数的一阶条件"})
state["verified_rounds"].append("A08")
state["phase_decisions"].append({"round":"A08","phase":"dev","gate":False,"articles_or_documents":179,"queries":560,
    "primary_metric":"MAP","r2_primary":met["r2"]["map"],"reference":"free","reference_primary":met["free"]["map"]})
state["observed_limits"].append("A08 相对可复用位置的平滑分配只高 0.013 个百分点。监督底分第二系数的训练梯度未收敛，原成绩全部保留。")
state["known_timed_stages"]["A08"]={"timed_seconds":ck["seconds"],"scope":"五种子训练和读出拟合"}
state["sum_of_nonoverlapping_reported_seconds"]=sum(g["timed_seconds"] for g in state["known_timed_stages"].values())
replace(repo/"research_state.json",json.dumps(state,ensure_ascii=False,indent=2)+"\n")
csvpath=repo/"实验总结果.csv"
with csvpath.open(encoding="utf-8-sig",newline="") as f:
    reader=csv.DictReader(f)
    fields=reader.fieldnames
    entries=list(reader)
for m,v in met.items():
    entries.append({"实验":"A08","材料":"QASPER 论文文本证据","阶段":"dev","文档或篇段数":179,"问题数":560,"方法":m,
                    "主指标名":"MAP","主指标值":v["map"],"Top1":v["top1"],"Recall3":v["recall3"],"MRR":v["mrr"],"阶段门槛通过":"false"})
buf=io.StringIO(newline="")
wr=csv.DictWriter(buf,fieldnames=fields,lineterminator="\n")
wr.writeheader()
wr.writerows(entries)
replace(csvpath,buf.getvalue(),"utf-8-sig")
log=repo/"research_log.md"
t=log.read_text(encoding="utf8").replace("A07 开发未通过。此前","A07、A08 均未通过开发门槛。此前")
t=t.replace("| A07 | ContractNLI 合同原文证据 | dev | 60 | 562 | MAP 79.54% | 监督底分 79.62% | 未通过 |",
  "| A07 | ContractNLI 合同原文证据 | dev | 60 | 562 | MAP 79.54% | 监督底分 79.62% | 未通过 |\n| A08 | QASPER 论文文本证据 | dev | 179 | 560 | MAP 36.76% | 可复用平滑分配 36.75% | 未通过 |")
t+="\nA08 在论文问答上相较监督底分提高 1.27 个百分点，但相对同响应矩阵上的可复用平滑分配仅提高 0.013 个百分点。训练分区梯度审计发现底分第二系数未充分优化。原公式、成绩、失败判定与底分诊断已分别归档。两个确认批均未开启。[A08 实验报告](正向语义诱导_独立实验_A08/实验报告.md)\n"
replace(log,t)
form=repo/"算法公式演变记录.md"
replace(form,form.read_text(encoding="utf8")+"\n## A08 问题成分的段内位置分配\n\n将三段问题表征对四个候选位置的非负响应在 24 种互不复用的分配上平滑聚合。配对估计显示，相对 64 种可复用分配的 MAP 差为 +0.013 个百分点，区间跨零。[A08 公式](正向语义诱导_独立实验_A08/protocol.md)\n")
doc=repo/"实验与原文档的对照.md"
replace(doc,doc.read_text(encoding="utf8")+"\nA08 在原生科学问答长文中比较五种子、全篇段落、匹配算力的多向量对照、同权重位置干预及文内问题错配。底分存在拟合偏差，已公布独立审计。未达到正式独立验收前置门槛。[A08 复核](正向语义诱导_独立实验_A08/desktop_verification.json)\n")
rec={"A07_index":old,"A08_updated_index":{n:sha(repo/n) for n in old},"A08_report":sha(rounddir/"实验报告.md"),
     "gradient_audit":sha(rounddir/"desktop/training_gradient_audit.json"),"desktop":sha(rounddir/"desktop_verification.json")}
with (ctl/"A08索引收据.json").open("x",encoding="utf8") as f:json.dump(rec,f,ensure_ascii=False,indent=2)
print("A08 indexes and snapshot verified")
