import csv
import datetime
import hashlib
import io
import json
import os
from pathlib import Path

control = Path(__file__).resolve().parent
repo = control.parent
frozen = control/"恢复前索引"
r7 = repo/"正向语义诱导_独立实验_A07"
def rd(p):
    return json.loads(p.read_text(encoding="utf8"))
def replace(p,s,enc="utf8"):
    tmp=p.with_name(p.name+".A07.writing")
    tmp.write_text(s,encoding=enc)
    os.replace(tmp,p)
def h(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
files = [x for x in frozen.iterdir() if x.is_file()]
assert len(files)==5 and all(h(repo/x.name)==h(x) for x in files)
x=rd(r7/"results/dev.json")
ck=rd(r7/"checkpoints/seal.json")
verify=rd(r7/"desktop_verification.json")
assert not x["gate"]["pass"] and verify["verification"]["dev"]["full_rankings_recomputed"]==56200
state=rd(frozen/"research_state.json")
state.update({"updated_beijing":datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(),
    "current_round":"A07","state":"A07 开发未通过，研究目标已恢复","in_progress":[],
    "active_formula":"A07 独立背景校准的条件多原型增量","next":"以新材料检验问题成分与段内不同位置的直接匹配",
    "previous_midnight_pause":"恢复前状态见 独立实验运行控制_20261201/恢复前索引。12 月 1 日按用户新指令恢复。"})
state["verified_rounds"].append("A07")
met=x["wordings"]["canonical"]["subsets"]["all"]["metrics"]
state["phase_decisions"].append({"round":"A07","phase":"dev","gate":False,"articles_or_documents":60,"queries":562,
    "source_groups":60,"primary_metric":"MAP","r2_primary":met["r2"]["map"],"reference":"base","reference_primary":met["base"]["map"]})
state["observed_limits"].extend(["A06 完整恢复双金句的比例低于 BM25","A07 增量相对监督底分的 MAP 差为 −0.09 个百分点。"])
state["known_timed_stages"]["A07"]={"timed_seconds":ck["seconds"],"scope":"完成的五种子拟合，不含库初始化错误、评估与闲置"}
state["sum_of_nonoverlapping_reported_seconds"]=sum(k["timed_seconds"] for k in state["known_timed_stages"].values())
replace(repo/"research_state.json",json.dumps(state,ensure_ascii=False,indent=2)+"\n")
with (frozen/"实验总结果.csv").open(encoding="utf-8-sig",newline="") as f:
    base=list(csv.DictReader(f))
fields=list(base[0])
for wording,w in x["wordings"].items():
    for method,v in w["subsets"]["all"]["metrics"].items():
        base.append({"实验":"A07","材料":"ContractNLI 独立来源合同","阶段":"dev-"+wording,"文档或篇段数":60,"问题数":562,"方法":method,
                     "主指标名":"MAP","主指标值":v["map"],"Top1":v["top1"],"Recall3":v["recall3"],"MRR":v["mrr"],"阶段门槛通过":"false"})
buf=io.StringIO(newline="")
wr=csv.DictWriter(buf,fieldnames=fields,lineterminator="\n")
wr.writeheader()
wr.writerows(base)
replace(repo/"实验总结果.csv",buf.getvalue(),"utf-8-sig")
log=(frozen/"research_log.md").read_text(encoding="utf8")
log=log.replace("更新于北京时间 2026-12-01T00:00:42+08:00。当前结论为**已按零点条件暂停**。",
    "12 月 1 日上午按新指令恢复。A07 开发未通过。此前六轮的零点封存索引保存在当日运行控制目录。")
needle="| A06 | MultiRC 明示双句证据 | dev | 60 | 337 | 前二找全 15.38% | 全文 BM25 26.94% | 未通过 |"
assert needle in log
log=log.replace(needle,needle+"\n| A07 | ContractNLI 合同原文证据 | dev | 60 | 562 | MAP 79.54% | 监督底分 79.62% | 未通过 |")
log=log.replace("其他各轮采用首位命中率。","A01 至 A05 采用首位命中率，A07 采用 MAP。")
log+="\n## 12 月 1 日恢复后的实验\n\nA07 在五种子、60 个未见来源上比较同一监督底分加不同响应。R2 相对底分差 −0.09 个百分点，95% 区间 −0.43 至 +0.21。两批确认未生成。桌面从作者原包独立重算 56,200 个排序。已计时阶段累计 "+format(state["sum_of_nonoverlapping_reported_seconds"],".1f")+" 秒，范围见状态表。[本轮报告](正向语义诱导_独立实验_A07/实验报告.md)\n"
replace(repo/"research_log.md",log)
formula=(frozen/"算法公式演变记录.md").read_text(encoding="utf8")
replace(repo/"算法公式演变记录.md",formula+"\n## A07 背景校准的多原型响应\n\n将节点与正证据原型的相似度按各成分在独立负例上的经验尾分布校准，以问题和文档文本确定聚合权重。将有界增量加到冻结监督检索底分，相对同底分 MAP 差 −0.09 个百分点。去校准及成分等权化均未使结果下降。[完整定义](正向语义诱导_独立实验_A07/protocol.md)\n")
alignment=(frozen/"实验与原文档的对照.md").read_text(encoding="utf8")
replace(repo/"实验与原文档的对照.md",alignment+"\n## 12 月 1 日续验\n\nA07 新增人工合同证据、未见题型、短标题措辞、监督底分及两项同权重干预。预注册的开发门槛未达到，独立确认保持封存。历史骨干未加载，本轮提供的是新公式和新数据上的受控检验。[A07 报告](正向语义诱导_独立实验_A07/实验报告.md)\n")
rec={"source_snapshot":{x.name:h(x) for x in files},"A07_updated_index":{x.name:h(repo/x.name) for x in files},
     "desktop_audit":h(r7/"desktop_verification.json"),"report":h(r7/"实验报告.md")}
with (control/"A07索引收据.json").open("x",encoding="utf8") as f:json.dump(rec,f,ensure_ascii=False,indent=2)
print("A07 administrative index recorded")
