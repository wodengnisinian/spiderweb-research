from pathlib import Path
import csv
import datetime
import hashlib
import io
import json
import os
import shutil
ctl=Path(__file__).resolve().parent
repo=ctl.parent
r=repo/"正向语义诱导_独立实验_A09"
def rd(p):return json.loads(p.read_text(encoding="utf8"))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,s,enc="utf8"):
    tmp=p.with_name(p.name+".A09.writing")
    tmp.write_text(s,encoding=enc)
    os.replace(tmp,p)
prior=rd(ctl/"A08索引收据.json")["A08_updated_index"]
assert all(sha(repo/n)==h for n,h in prior.items())
hold=ctl/"A08封存索引"
hold.mkdir(exist_ok=False)
for name in prior:shutil.copy2(repo/name,hold/name)
x=rd(r/"results/dev.json")
ck=rd(r/"weights/seal.json")
verify=rd(r/"desktop_verification.json")
assert verify["cpu_replay"]["dev"]["full_identical"]==35000 and not x["gate"]["pass"]
s=rd(repo/"research_state.json")
s["updated_beijing"]=datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
s.update({"current_round":"A09","state":"A09 开发未通过，研究总目标继续","in_progress":[],"active_formula":"A09 当前及前次发言对正文与标题的定向正响应",
          "next":"核查新材料中语义成分是否有独立的人工金标，并事前估计去重后的文档簇覆盖。"})
s["verified_rounds"].append("A09")
metric=x["subsets"]["all"]["metrics"]
s["phase_decisions"].append({"round":"A09","phase":"dev","gate":False,"articles_or_documents":27,"queries":700,
    "primary_metric":"MAP","r2_primary":metric["r2"]["map"],"reference":"maxsim","reference_primary":metric["maxsim"]["map"]})
s["observed_limits"].append("A09 去重后仅 27 份文档，未达到 40 份要求。五种子上的 MAP 均低于条件 MaxSim。")
s["known_timed_stages"]["A09"]={"timed_seconds":ck["seconds"],"scope":"成功的五种子训练和有界读出"}
s["sum_of_nonoverlapping_reported_seconds"]=sum(v["timed_seconds"] for v in s["known_timed_stages"].values())
write(repo/"research_state.json",json.dumps(s,ensure_ascii=False,indent=2)+"\n")
cp=repo/"实验总结果.csv"
with cp.open(encoding="utf-8-sig",newline="") as f:
    rows=csv.DictReader(f);header=rows.fieldnames;items=list(rows)
for name,v in metric.items():
    items.append({"实验":"A09","材料":"Doc2Dial 用户对话与公共服务信息","阶段":"dev","文档或篇段数":27,"问题数":700,
       "方法":name,"主指标名":"MAP","主指标值":v["map"],"Top1":v["top1"],"Recall3":v["recall3"],"MRR":v["mrr"],"阶段门槛通过":"false"})
out=io.StringIO(newline="")
writer=csv.DictWriter(out,fieldnames=header,lineterminator="\n");writer.writeheader();writer.writerows(items)
write(cp,out.getvalue(),"utf-8-sig")
log=repo/"research_log.md"
v=log.read_text(encoding="utf8").replace("A07、A08 均未通过开发门槛。","A07 至 A09 已完成，均未通过开发门槛。")
v=v.replace("| A08 | QASPER 论文文本证据 | dev | 179 | 560 | MAP 36.76% | 可复用平滑分配 36.75% | 未通过 |",
            "| A08 | QASPER 论文文本证据 | dev | 179 | 560 | MAP 36.76% | 可复用平滑分配 36.75% | 未通过 |\n| A09 | Doc2Dial 公共服务指南 | dev | 27 | 700 | MAP 26.42% | 条件 MaxSim 27.22% | 未通过 |")
v+="\nA09 在新数据上完成双精度解析梯度修复。独立开发去重后有 27 份文档、700 题，R2 相对条件 MaxSim 差 −0.80 个百分点。总目标继续，原独立确认均封存。截至 A09，按各轮已登记口径累计计时 "+format(s["sum_of_nonoverlapping_reported_seconds"],".1f")+" 秒。[A09 报告](正向语义诱导_独立实验_A09/实验报告.md)\n"
write(log,v)
p=repo/"算法公式演变记录.md"
write(p,p.read_text(encoding="utf8")+"\n## A09 对话角色与正文、标题的配对\n\n根据当前和前一条发言的文本确定配对权重，聚合两个正响应的平滑几何平均。以解析梯度优化强底分及每个增量的方法系数，并对有效边界核验。去重后开发文档数不足，五个种子的正式排序均低于条件 MaxSim。[公式与判据](正向语义诱导_独立实验_A09/protocol.md)\n")
p=repo/"实验与原文档的对照.md"
write(p,p.read_text(encoding="utf8")+"\nA09 在两个现有服务领域以正文与小节标题检验成分匹配，在两个全新领域保留了确认材料。因 27 份去重后的开发文档低于门槛且强对照占优，两批未传入服务器。该轮正式 35,000 条排序在 Windows CPU 上从零载入冻结参数后完整复现。[A09 复算](正向语义诱导_独立实验_A09/desktop_verification.json)\n")
with (ctl/"A09索引收据.json").open("x",encoding="utf8") as f:json.dump({"previous":prior,"A09_updated_index":{n:sha(repo/n) for n in prior},
    "A09_report":sha(r/"实验报告.md"),"A09_desktop":sha(r/"desktop_verification.json")},f,ensure_ascii=False,indent=2)
print("A09 registered")
