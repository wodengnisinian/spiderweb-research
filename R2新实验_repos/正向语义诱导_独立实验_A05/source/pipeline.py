"""Foreground controller. The external deadline supervisor owns this process group."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent.parent
def utc():
    return datetime.now(timezone.utc).isoformat()
def hx(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        while b:=f.read(262144):
            h.update(b)
    return h.hexdigest()
def read(path):
    with path.open(encoding="utf8") as f:
        return json.load(f)
def save(path,obj):
    assert not path.exists()
    temp=path.with_name(path.name+".new")
    with temp.open("w",encoding="utf8") as f:
        json.dump(obj,f,ensure_ascii=False,allow_nan=False,indent=2)
    os.replace(temp,path)
def verify():
    lock=read(ROOT/"preanalysis_commitment.json")
    assert all(hx(ROOT/p)==h for p,h in lock["files"].items())
    return hx(ROOT/"preanalysis_commitment.json")
def phase(script,stage):
    verify()
    exe="/usr/bin/python3" if script=="corpus.py" else sys.executable
    print(utc(),stage,script,flush=True)
    subprocess.run([exe,"-I","-B","-u","-X","utf8",str(ROOT/"source"/script),stage],check=True,cwd=ROOT)
def collect(stage):
    rc=ROOT/"acquisition"/(stage+"_receipt.json")
    if not rc.is_file():
        phase("corpus.py",stage)
    receipt=read(rc)
    assert all(hx(ROOT/"data"/stage/(k+".jsonl"))==receipt[k+"_sha256"] for k in ("inputs","labels"))

def main():
    assert sys.flags.isolated and sys.dont_write_bytecode
    lock=verify()
    if not (ROOT/"preflight_receipt.json").exists():
        phase("worker.py","preflight")
    assert read(ROOT/"preflight_receipt.json")["commitment"]==lock
    collect("fit")
    if not (ROOT/"checkpoint_seal.json").is_file():
        phase("worker.py","fit")
    ck=hx(ROOT/"checkpoint_seal.json")
    collect("dev")
    if not (ROOT/"logs/dev_result.json").is_file():
        phase("worker.py","dev")
    result={"dev":read(ROOT/"logs/dev_result.json")}
    gate=result["dev"]["passes"]
    decision=ROOT/"development_decision.json"
    if not decision.is_file():
        save(decision,{"utc":utc(),"dev_result_sha256":hx(ROOT/"logs/dev_result.json"),
                       "checkpoint_sha256":ck,"open_confirmation":gate})
    assert read(decision)["open_confirmation"]==gate
    if gate:
        for split in ("confirm_a","confirm_b"):
            collect(split)
        for split in ("confirm_a","confirm_b"):
            assert hx(ROOT/"checkpoint_seal.json")==ck
            if not (ROOT/"logs"/(split+"_result.json")).exists():
                phase("worker.py",split)
            result[split]=read(ROOT/"logs"/(split+"_result.json"))
    assert hx(ROOT/"checkpoint_seal.json")==ck and verify()==lock
    passed=bool(gate and all(result[s]["passes"] for s in ("confirm_a","confirm_b")))
    out=ROOT/"results.json"
    if not out.exists():
        save(out,{"utc":utc(),"both_confirmed":passed,"stages":result})
    expected=[p for folder in ("source","acquisition","data","checkpoints","logs","predictions") for p in (ROOT/folder).rglob("*") if p.is_file()]
    expected.extend(ROOT/p for p in ("protocol.md","来源说明.md","preanalysis_commitment.json","preflight_receipt.json","checkpoint_seal.json","development_decision.json","results.json"))
    save(ROOT/"manifest.json",{"utc":utc(),"files":{p.relative_to(ROOT).as_posix():hx(p) for p in expected}})
    print(utc(),"A05 completed",{"dev":gate,"both_confirmed":passed},flush=True)
if __name__=="__main__":
    main()
