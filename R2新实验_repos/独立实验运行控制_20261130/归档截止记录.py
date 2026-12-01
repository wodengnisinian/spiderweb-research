"""Record the server's actual pause observation and the verified recovery positions."""
from datetime import datetime,timezone,timedelta
import hashlib
import json
from pathlib import Path
D=Path(__file__).resolve().parent
ROOT=D.parent
LIMIT=datetime(2026,11,30,16,tzinfo=timezone.utc)
def read(p):
    with p.open(encoding="utf8") as f:return json.load(f)
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def main():
    assert datetime.now(timezone.utc)>=LIMIT
    receipt=D/"midnight_pause_receipt.json";cut=read(receipt)
    when=datetime.fromisoformat(cut["utc"])
    assert cut["state"]=="paused" and datetime.fromisoformat(cut["cutoff_utc"])==LIMIT and when>=LIMIT
    state=read(ROOT/"research_state.json")
    assert state["state"]=="已按零点条件暂停" and not state["in_progress"] and state["best_confirmed_formula"] is None
    archived={}
    for n in range(1,7):
        label=f"A{n:02d}"
        r=ROOT/("正向语义诱导_独立实验_"+label)
        evidence="overlap_and_integrity_audit.json" if label=="A02" else "desktop_verification.json"
        result=read(r/"results.json")
        success=result["all_A01_gates_passed"] if label=="A01" else result["both_pass"] if label=="A02" else result["both_confirmed"]
        assert not success,label
        assert (r/"实验报告.md").exists()
        archived[label]={"result_sha256":sha(r/"results.json"),"checkpoint_sha256":sha(r/"checkpoint_seal.json"),
                         "manifest_sha256":sha(r/"manifest.json"),"verification_sha256":sha(r/evidence)}
    records={"observed_on_host_beijing":when.astimezone(timezone(timedelta(hours=8))).isoformat(timespec="milliseconds"),
             "server_state":"paused","affected_owned_groups":cut["affected_own_job_groups"],"all_six_ended_without_final_evidence":True,
             "remote_receipt_sha256":sha(receipt),"archived_rounds":archived}
    out=D/"截止归档核查.json"
    if out.exists():assert read(out)==records
    else:
        with out.open("x",encoding="utf8") as f:json.dump(records,f,ensure_ascii=False,indent=2)
    t=records["observed_on_host_beijing"]
    n=len(cut["affected_own_job_groups"])
    text=["# 北京时间零点条件暂停执行记录","",f"服务器实际写入暂停状态的时间是 {t}。六轮均已结束，且正式证据未达到独立、稳定的正向语义证据定位标准。","",
          f"截止控制器记录的本任务现场暂停进程组数为 {n}。"+("各轮在截止前完成了训练与核验，零点后本系列禁止启动新的实验任务。" if n==0 else "受影响进程组的标识和编号见远端回执。零点后本系列禁止启动新的实验任务。"),"",
          "最后完成的是 A06。各轮检查点、已封存的预测、预注册判定、原始材料与桌面复核均已归档。A06 的末轮状态包括七种训练方法、五个随机种子。没有待接续的在途训练轮次。","",
          "已核对六轮的结果、检查点总清单、文件清单和独立复核记录。暂停适用于本实验系列；云主机的开关机及平台计费状态没有在此过程中操作。","",
          "[服务器暂停回执](midnight_pause_receipt.json) · [归档核查](截止归档核查.json) · [研究状态](../research_state.json) · [各轮结果](../research_log.md)"]
    report=D/"零点暂停记录.md"
    content="\n".join(text)+"\n"
    if report.exists():assert report.read_text(encoding="utf8")==content
    else:
        with report.open("x",encoding="utf8") as f:f.write(content)
    print(t,"paused",n,"active groups frozen;",len(archived),"complete archives")
if __name__=="__main__":main()
