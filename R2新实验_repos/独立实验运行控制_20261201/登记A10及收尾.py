"""Append the A10 results and close this series without changing the earlier signed index."""
from datetime import datetime, timezone, timedelta
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import shutil

control = Path(__file__).resolve().parent
root = control.parent
study = root / "正向语义诱导_独立实验_A10"
preparation = root / "正向语义诱导_独立实验_A11"
overview = root / "实验收尾报告_20261201.md"
previous = json.loads((control / "A09索引收据.json").read_text(encoding="utf8"))["A09_updated_index"]

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def load(path):
    return json.loads(path.read_text(encoding="utf8"))

def json_bytes(obj):
    return (json.dumps(obj, ensure_ascii=False, indent=2) + "\n").encode("utf8")

def publish(path, content):
    tmp = path.with_name(path.name + ".A10.writing")
    with tmp.open("wb") as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)

receipt = control / "A10索引收据.json"
if receipt.exists():
    sealed = load(receipt)
    assert all(digest(root / k) == v for k, v in sealed["A10_updated_index"].items())
    assert all(digest(root / k) == v for k, v in sealed["closeout_artifacts"].items())
    print("Verified previously published A10 closeout")
    raise SystemExit(0)

snapshot = control / "A09封存索引"
snapshot.mkdir(exist_ok=True)
for name, old in previous.items():
    backup = snapshot / name
    if not backup.exists():
        assert digest(root / name) == old, name
        shutil.copy2(root / name, backup)
    assert digest(backup) == old, name

published_at = datetime.fromtimestamp(overview.stat().st_mtime, timezone(timedelta(hours=8))).isoformat()
stage = load(study / "results/dev.json")
decision = load(study / "decision.json")
fit = load(study / "weights/seal.json")
verification = load(study / "desktop_verification.json")
mismatch = load(study / "desktop/replay_differences.json")
trace = load(study / "desktop/trace_comparison.json")
server = load(study / "desktop/closeout_server.json")
isolation = load(control / "十轮输入与权重清单对照.json")
steward = load(study / "acquisition/blind_inventory.json")
manifest = load(study / "manifest.json")["files"]
registration = load(study / "registration.json")["files"]
assert len(manifest) == server["sha256_verified"] == verification["manifest_files"] == 65
assert all(digest(study / k) == v for k, v in manifest.items())
assert len(registration) == 19 and all(digest(study / k) == v for k, v in registration.items())
assert decision["protocol_seal"] == digest(study / "registration.json")
assert not stage["gate"]["pass"] and decision["stages"] == {"dev": False}
assert not decision["confirmation_opened"] and not server["server_confirmation_files"]
assert not server["research_workers_excluding_this_read_only_check"] and not server["A11_run_directory_present"]
assert server["gpu_compute_processes_reported"] == 0 and all(v == 0 for v in server["exit_codes"].values())
assert (study / "closeout_integrity.exit").read_text().strip() == "0"
assert len(isolation["pairs"]) == 45 and not any(isolation["pairs"].values())
assert verification["metrics"]["dev"]["rankings_recomputed"] == 60200
assert verification["cpu_checkpoint_replay"]["dev"]["top1_identical"] == 60200
assert mismatch["changed_rankings"] == 14 and not mismatch["switch_credit_changes"] and mismatch["queries_with_ap_change"] == 0
assert trace["matching_registered_full_order"]["linux_gpu"] == 14
confirm_sha = {}
for s in ("confirm_early", "confirm_late"):
    file = study / "acquisition/packages" / (s + ".jsonl.gz")
    confirm_sha[s] = digest(file)
    assert confirm_sha[s] == steward["sources"][s]["compressed_sha256"]
prep_files = sorted(p.relative_to(preparation).as_posix() for p in preparation.rglob("*") if p.is_file())
assert prep_files == ["acquisition/essay_source.json", "acquisition/raw/ArgumentAnnotatedEssays-2.0.zip", "acquisition/材料可行性登记.md"]
assert digest(preparation / prep_files[1]) == load(preparation / prep_files[0])["sha256"]

out = {}
state = load(snapshot / "research_state.json")
assert state["current_round"] == "A09" and state["verified_rounds"][-1] == "A09" and state["best_confirmed_formula"] is None
state.update({
    "updated_beijing": published_at, "current_round": "A10", "state": "A10 完成后按用户指令收尾，总目标尚未获得独立确认",
    "program_status": "paused_by_user_after_A10", "in_progress": [], "active_formula": "A10 同一窗口内的结局响应与结果报告语言正向耦合（最后一次检验）",
    "next": "本次系列已收尾。A11 仅留有材料准备记录。",
    "server_status_at_closeout": {"source": "正向语义诱导_独立实验_A10/desktop/closeout_server.json", "research_workers": 0,
                                 "gpu_compute_processes": 0, "ssh": "按用户要求保留，实例运行"},
    "pending_confirmations_at_closeout": {"A10": "开发未过门槛，两个保留队列均未上传和评分"}
})
state["verified_rounds"].append("A10")
for subset, phase, label, unit in (("all", "dev", "MAP", "questions"), ("switch", "dev-自然问题对", "方向判别率", "natural_pairs")):
    counts = stage["counts"][subset]
    metrics = stage["subsets"][subset]["metrics"]
    metric_key = "map" if subset == "all" else "switch_accuracy"
    record = {"round": "A10", "phase": phase, "gate": False, "articles_or_documents": counts["articles"],
              unit: counts["examples"], "primary_metric": label, "r2_primary": metrics["r2"][metric_key],
              "reference": "independent", "reference_primary": metrics["independent"][metric_key],
              "paired_difference": stage["subsets"][subset]["r2_minus"]["independent"]}
    state["phase_decisions"].append(record)
state["observed_limits"].append("A10 文档及问题对覆盖均达标，相对分别匹配窗口的全文 MAP 差为 +0.011 个百分点，方向判别率差为 +0.040 个百分点。两项区间均跨零。桌面复算的 14 条较低位次差异未改变任何一题 AP 或问题对判分。")
state["known_timed_stages"]["A10"] = {"timed_seconds": fit["seconds"], "scope": "从本轮训练数据拟合共享表示、五种子投影和全部有界读出，不包括采集、评分和归档"}
state["sum_of_nonoverlapping_reported_seconds"] = sum(v["timed_seconds"] for v in state["known_timed_stages"].values())
out["research_state.json"] = json_bytes(state)

original_csv = (snapshot / "实验总结果.csv").read_bytes()
rows = list(csv.DictReader(io.StringIO(original_csv.decode("utf-8-sig"), newline="")))
assert all(v["实验"] != "A10" for v in rows) and original_csv.endswith(b"\n")
header = list(rows[0])
buffer = io.StringIO(newline="")
writer = csv.DictWriter(buffer, fieldnames=header, lineterminator="\n")
for subset, phase, primary_name, field in (("all", "dev", "MAP", "map"),
                                        ("switch", "dev-自然问题对", "方向判别率（问题数列计对）", "switch_accuracy")):
    batch = stage["counts"][subset]
    for method, scores in stage["subsets"][subset]["metrics"].items():
        row = {"实验": "A10", "材料": "Evidence Inference 2.0 论文与人工证据", "阶段": phase, "文档或篇段数": batch["articles"],
               "问题数": batch["examples"], "方法": method, "主指标名": primary_name, "主指标值": scores[field], "阶段门槛通过": "false"}
        if subset == "all":
            row.update({"Top1": scores["top1"], "Recall3": scores["recall3"], "MRR": scores["mrr"]})
        writer.writerow(row)
out["实验总结果.csv"] = original_csv + buffer.getvalue().encode("utf8")
assert len(list(csv.DictReader(io.StringIO(out["实验总结果.csv"].decode("utf-8-sig"), newline="")))) == len(rows) + 20

log = (snapshot / "research_log.md").read_text(encoding="utf8")
intro = "12 月 1 日上午按新指令恢复。A07 至 A09 已完成，均未通过开发门槛。"
assert log.count(intro) == 1
log = log.replace(intro, "12 月 1 日上午恢复后，A07 至 A10 已完成，均未通过开发门槛。按用户指令，本次系列在 A10 结束后收尾，SSH 连接保留。")
anchor = next(line for line in log.splitlines() if line.startswith("| A09 |"))
log = log.replace(anchor, anchor + "\n| A10 | Evidence Inference 2.0 论文证据 | dev | 333 | 1,204 | MAP 67.574% | 分别匹配窗口 67.563% | 未通过 |\n| A10 | 同治疗字段、不同结局的自然问题对 | dev | 221 | 1,171 对 | 方向判别 92.525% | 分别匹配窗口 92.484% | 未通过 |")
log += "\nA10 的样本量达标。两个主指标相对等参数窗口对照的增益均远小于 3 个百分点，区间跨零。两份独立确认包保持封存。按各轮登记范围，已计时部分累计 " + f"{state['sum_of_nonoverlapping_reported_seconds']:.1f}" + " 秒。全部十轮均已归档。[A10 报告](正向语义诱导_独立实验_A10/实验报告.md) · [本次收尾报告](实验收尾报告_20261201.md)\n"
out["research_log.md"] = log.encode("utf8")
name = "算法公式演变记录.md"
out[name] = (snapshot / name).read_bytes() + "\n## A10 结局匹配与结果报告在同一窗口的耦合\n\n在全文候选中对结局匹配与报告语言概率的同窗口正向乘积做平滑最大值聚合，并用三个非负系数加到共同冻结底分上。分别匹配窗口、同窗加法、窗口移位和同文结局交换可区分通道作用。333 篇开发论文的强对照比较未显示达到预注册幅度的独立增益；221 篇自然问题对也未达到方向判别条件。最后一次正式试验为 A10。[本轮公式](正向语义诱导_独立实验_A10/protocol.md) · [阶段决定](正向语义诱导_独立实验_A10/decision.json)\n".encode("utf8")
name = "实验与原文档的对照.md"
out[name] = (snapshot / name).read_bytes() + "\nA10 用人工标注的干预、对照和结局构造同篇真实问题对，以两个预注册指标分别度量全文定位和被问结局变化后的定位方向。两项相对等参数分别匹配窗口对照的差值分别仅 +0.011、+0.040 个百分点。两份独立确认包保持封存。按本次截止指令，A01 至 A10 的证据仍不足以独立确认原研究命题。原始协议、公式、全部方法与数据来源可从收尾报告查阅。[十轮收尾报告](实验收尾报告_20261201.md) · [A10 桌面复算](正向语义诱导_独立实验_A10/desktop_verification.json)\n".encode("utf8")

assert set(out) == set(previous)
for name, content in out.items():
    target = root / name
    new_hash = hashlib.sha256(content).hexdigest()
    observed = digest(target)
    assert observed in (previous[name], new_hash), f"Concurrent modification of {name}"
    if observed != new_hash:
        publish(target, content)
artifacts = [overview, study/"实验报告.md", study/"manifest.json", study/"registration.json", study/"decision.json",
             study/"desktop_verification.json", study/"desktop/window_diagnosis.json", study/"desktop/trace_comparison.json",
             study/"desktop/replay_differences.json", study/"desktop/closeout_server.json", study/"closeout_integrity.exit",
             control/"十轮输入与权重清单对照.json", control/"核查十轮清单.py", Path(__file__)]
artifacts.extend(p for p in (study/"desktop").iterdir() if p.is_file() and p not in artifacts)
artifacts.extend(preparation / p for p in prep_files)
record = {"timestamp_beijing": published_at, "previous": previous, "A10_updated_index": {n: digest(root / n) for n in previous},
          "closeout_artifacts": {p.relative_to(root).as_posix(): digest(p) for p in artifacts},
          "unopened_confirmation_package_digests": confirm_sha, "registered_rounds": 10, "A10_csv_rows_added": 20,
          "active_research_jobs": 0, "A11_formal_run": False, "ssh_at_closeout": "retained_on_user_request"}
with receipt.open("xb") as f:
    f.write(json_bytes(record))
print("Signed 5 indexes and", len(record["closeout_artifacts"]), "closeout artifacts; rows", len(rows), "to", len(rows)+20)
