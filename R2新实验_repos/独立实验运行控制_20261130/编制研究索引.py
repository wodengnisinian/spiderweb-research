"""Produce the requested reporting index from aggregate receipts, outside all model input trees."""
import csv
from datetime import datetime,timezone,timedelta
import hashlib
import io
import json
import os
from pathlib import Path

DIR=Path(__file__).resolve().parent
BASE=DIR.parent
ROUND={f"A{x:02}":BASE/f"正向语义诱导_独立实验_A{x:02}" for x in range(1,7)}
SOURCES={"A01":"新生成双约束登记卡","A02":"RFC Editor 核实勘误及文内章节","A03":"英国议会书面问答","A04":"美国法典 USLM 条文引证","A05":"SQuAD v1.1 人工答案段落","A06":"MultiRC 明示双句证据"}
AGG={"A01":"results","A02":"batches","A03":"splits","A04":"splits","A05":"stages","A06":"stages"}
GATE={"A01":"dev_gate","A02":"gate","A03":"passes_registered_gate","A04":"passes","A05":"passes","A06":"passes"}
MODEL={"A01":"均匀多向量","A02":"均匀多向量","A03":"条件 MaxSim","A04":"全文 BM25","A05":"条件 MaxSim","A06":"全文 BM25"}
MKEY={"A01":"uniform_multi","A02":"uniform_multi","A03":"maxsim","A04":"bm25","A05":"maxsim","A06":"bm25"}
def read(p):
    with p.open(encoding="utf8") as f:
        return json.load(f)
def sha(data):
    return hashlib.sha256(data).hexdigest()
def write_safe(path,data,previous):
    if path.exists():
        old=path.read_bytes()
        if old==data:
            return
        if path.name not in previous or sha(old)!=previous[path.name]:
            raise RuntimeError("现有文件已由其他人修改，需要保留原稿 "+str(path))
    tmp=path.with_name(path.name+".index.pending")
    tmp.write_bytes(data)
    os.replace(tmp,path)
def main():
    tz=timezone(timedelta(hours=8))
    now=datetime.now(tz).isoformat(timespec="seconds")
    record=DIR/"research_index_hashes.json"
    previous=read(record)["hashes"] if record.exists() else {}
    cutoff=DIR/"midnight_pause_receipt.json"
    outputs={}
    lines=[]
    rows=[]
    verified=[]
    stage_pass=[]
    resources={}
    for code,folder in ROUND.items():
        if not folder.is_dir():
            continue
        if not (folder/"results.json").is_file():
            continue
        obj=read(folder/"results.json")
        ver="overlap_and_integrity_audit.json" if code=="A02" else "desktop_verification.json"
        if not (folder/ver).is_file():
            continue
        assert (folder/"实验报告.md").is_file()
        verified.append(code)
        if code=="A01":
            resources[code]={"timed_seconds":obj["total_seconds"],"scope":"正式执行程序"}
        elif code=="A02":
            resources[code]={"timed_seconds":obj["scoring_seconds"],"scope":"仅盲评评分程序"}
        elif code=="A03":
            resources[code]={"timed_seconds":obj["seconds"],"scope":"正式流水线"}
        elif code=="A04":
            resources[code]={"timed_seconds":obj["elapsed_this_invocation_seconds"],"scope":"正式流水线"}
        else:
            resources[code]={"timed_seconds":read(folder/"checkpoint_seal.json")["fit_seconds"],"scope":"训练"}
        for stage,v in obj[AGG[code]].items():
            nd=v.get("documents",v.get("articles",v.get("passages")))
            nq=v.get("queries",v.get("questions"))
            g=v[GATE[code]]
            def scores(m):
                s=v["arms"][m]
                return s.get("all",s)
            primary="complete_at_2" if code=="A06" else "top1"
            mt=scores("r2")[primary]
            comp=scores(MKEY[code])[primary]
            lines.append(f"| {code} | {SOURCES[code]} | {stage} | {nd} | {nq} | {("前二找全" if code=="A06" else "首位命中")} {mt:.2%} | {MODEL[code]} {comp:.2%} | "+("通过" if g else "未通过")+" |")
            for arm in v["arms"]:
                ms=scores(arm)
                rows.append([code,SOURCES[code],stage,nd,nq,arm,primary,format(ms[primary],".12g"),*[format(ms[k],".12g") if k in ms else "" for k in ("top1","recall3","mrr","complete_at_2","recall_at_2","any_top1","mrr_first","complete_at_3")],str(g).lower()])
            stage_pass.append({"round":code,"phase":stage,"gate":bool(g),"articles_or_documents":nd,"queries":nq,
                               "primary_metric":primary,"r2_primary":mt,"reference":MKEY[code],"reference_primary":comp})
    completed=any(code in verified and read(ROUND[code]/"results.json")["both_confirmed"] for code in ("A05","A06"))
    paused=cutoff.exists() and not completed
    state="已按零点条件暂停" if paused else "已核验两个确认批" if completed else "尚未达到独立稳定的证据定位标准"
    inprogress=[] if paused or completed else [k for k,v in ROUND.items() if v.is_dir() and k not in verified]
    time_sum=sum(r["timed_seconds"] for r in resources.values())
    txt=["# SpiderWeb 正向语义诱导实验日志","",f"更新于北京时间 {now}。当前结论为**{state}**。","","| 轮次 | 材料 | 阶段 | 文档 | 问题 | R2 本轮主指标 | 同批参照 | 判定 |","|---|---|---|---:|---:|---:|---|---|",*lines,"",
         "A06 的主指标为完整找全两句证据的比例。其他各轮采用首位命中率。各轮从独立来源建立数据，在本轮内训练对照、预注册判据并封存预测。每行只比较同一批中的方法。完整基线、逐种子结果和配对区间见各轮实验报告。A03 的主指标按日期等权，其余数据的聚类单位见各自协议。"]
    if inprogress:
        txt+=["", "进行中的轮次为 "+ "、".join(inprogress)+"，待完成封存与桌面核验后再写入结果表。"]
    txt+=["","## 已核查的观察","",
          "A01 的强对照在开发集已达 99.63%，其剩余提升空间小于预注册的有意义增益。A02 的同一公式在两个独立确认批未能稳定超过对照。A03 的问题成分权重干预影响首位命中，局部窗口打乱的影响却接近零。A04 的成对项使拟合集的首位命中率上升，在未见编中方向相反。"]
    if "A05" in verified:
        txt+=["", "A05 完成官方答案字符位置与全篇排名复核。开发、机制对照和独立确认是否达到门槛均写入本轮报告。"]
    if "A06" in verified:
        txt+=["","A06 在 41 部未见原作的 337 个问题上同时找全两句的比例为 15.38%，BM25 为 26.94%。两个确认来源按预注册规则均未构建。全部公式试验已收尾。"]
    txt+=["","已收集阶段的计时合计 "+f"{time_sum:.1f} 秒。各轮计时范围不同，详见 research_state.json。此数值不包含所有下载、归档和算力服务器闲置时间。","",
          "原提示词曾要求载入历史冻结模型。用户后来要求全新实验及数据隔离，独立系列没有加载历史权重，不能据这些结果声称已复现历史 mix2r_aug 骨干的性能。","",
          "截止时间为北京时间 2026 年 12 月 1 日 00:00。独立截止控制器的安装凭证、到点状态及各轮恢复点均在对应目录。"]
    outputs["research_log.md"]=("\n".join(txt)+"\n").encode("utf8")
    s=io.StringIO(newline="")
    wr=csv.writer(s);wr.writerow(["实验","材料","阶段","文档或篇段数","问题数","方法","主指标名","主指标值","Top1","Recall3","MRR","前二找全","Recall2","首位任一金句","首个金句MRR","前三找全","阶段门槛通过"])
    wr.writerows(rows)
    outputs["实验总结果.csv"]=s.getvalue().encode("utf-8-sig")
    theory=["# 算法公式演变记录","","同一轮的模型、对照、消融与干预共享该轮的独立材料。下列公式描述不携带其他轮的样本或估计参数。","",
            "| 轮次 | 设计与检验 |","|---|---|",
            "| A01 | 按问题成分给权，以平滑合取读出各成分的最佳节点响应，并与独立训练的均匀多向量比较。 |",
            "| A02 | 在真实勘误定位任务中，用文本特征估计问题条件下各局部成分的响应，比较加权、均匀及纯词面计算，在两批未见 RFC 上确认。 |",
            "| A03 | 用拟合材料中跨折估计的词项关联形成窗口响应，等权组合先跨窗口再合取与先窗口内合取两条路径，并打乱窗口对齐。 |",
            "| A04 | 从零端到端学习局部向量，加性响应上增加正的成对乘积。均匀权重时乘积项为平均响应的平方减去按成分数缩放的方差。 |",
            "| A05 | 在每个窗口对有界响应作均值与软最小值的凸组合，再跨窗口汇合。等量抬高全部响应时仅带来等量平移，每个训练方法都获得同样的人工答案窗口辅助监督。 |",
            "| A06 | 两个问题成分分别在全部句子上归一化，对同一节点作正向并集读出，并对人工标注的两句使用无序集合监督。 |","","各轮锁定版本、数学检查、种子、训练预算与失败机制均可在对应目录复算。"]
    outputs["算法公式演变记录.md"]=("\n".join(theory)+"\n").encode("utf8")
    state_dict={"updated_beijing":now,"current_round":inprogress[-1] if inprogress else verified[-1],"state":state,"verified_rounds":verified,"in_progress":inprogress,
        "active_formula":"A06 双证据正向并集读出","best_confirmed_formula":next((k for k in ("A05","A06") if k in verified and read(ROUND[k]/"results.json")["both_confirmed"]),None),
        "research_endpoint":"正向语义诱导具有独立、稳定的证据定位价值","phase_decisions":stage_pass,
        "observed_limits":["A01 强基线开发成绩接近上限","A02 两个独立确认批未稳定超过强对照","A03 窗口干预近零","A04 训练优势在独立编上逆转","A05 相对条件 MaxSim 只有小幅开发差异，关闭软最小值没有降低首位命中"],
        "known_timed_stages":resources,"sum_of_nonoverlapping_reported_seconds":time_sum,
        "historical_H1_H2_H3":"全新材料与随机初始化，历史模型未作为输入，未作历史权重一致性复验",
        "midnight_cutoff_beijing":"2026-12-01T00:00:00+08:00","midnight_receipt_present":cutoff.exists(),
        "next":"保留恢复位置，等待用户明确恢复" if paused else "独立确认结论归档" if completed else "六轮已复核，等待北京时间零点执行条件暂停" if "A06" in verified else "核实登记实验的机制对照与盲评结果，服从零点条件暂停"}
    outputs["research_state.json"]=(json.dumps(state_dict,ensure_ascii=False,indent=2)+"\n").encode("utf8")
    for name,content in outputs.items():
        write_safe(BASE/name,content,previous)
    record_tmp=record.with_suffix(".pending")
    record_tmp.write_text(json.dumps({"utc":datetime.now(timezone.utc).isoformat(),"hashes":{k:sha(v) for k,v in outputs.items()}},indent=2,ensure_ascii=False),encoding="utf8")
    os.replace(record_tmp,record)
    print(state,len(rows),verified,inprogress)
if __name__=="__main__":
    main()
