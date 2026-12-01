"""Run prospective phases as foreground children of the user's deadline supervisor."""
import datetime,hashlib,json,os,subprocess,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent;SRC=ROOT/"source"
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def hx(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        while b:=f.read(262144):h.update(b)
    return h.hexdigest()
def read(p):
    with p.open(encoding="utf8") as f:return json.load(f)
def js(p,x):
    with p.open("x",encoding="utf8") as f:json.dump(x,f,ensure_ascii=False,allow_nan=False,indent=2)
def verify():
    inputs=read(ROOT/"preanalysis_commitment.json")["files"]
    assert all(hx(ROOT/k)==v for k,v in inputs.items())
    a=read(ROOT/"acquisition/registration.json")
    assert a["protocol"]==inputs["protocol.md"] and a["collector"]==inputs["source/corpus.py"]
    return inputs
def data_ok(group):
    base=ROOT/"data"/group;rc=read(ROOT/"acquisition"/(group+"_receipt.json"))
    assert hx(base/"inputs.jsonl")==rc["inputs"] and hx(base/"labels.jsonl")==rc["labels"]
def exec_stage(source,stage):
    print(utc(),source,stage,flush=True)
    exe=sys.executable if source=="worker.py" else "/usr/bin/python3"
    subprocess.run([exe,"-I","-B","-u","-X","utf8",str(SRC/source),stage],cwd=ROOT,check=True)
def main():
    assert sys.flags.isolated and sys.dont_write_bytecode
    verify();start=time.monotonic();assert not (ROOT/"results.json").exists()
    for n in ("logs","checkpoints","predictions"):(ROOT/n).mkdir(exist_ok=True)
    data_ok("fit")
    if not (ROOT/"checkpoint_seal.json").exists():exec_stage("worker.py","fit")
    seal=hx(ROOT/"checkpoint_seal.json")
    if not (ROOT/"data/dev").exists():exec_stage("corpus.py","dev")
    if not (ROOT/"logs/dev_result.json").exists():exec_stage("worker.py","dev")
    data_ok("dev");results={"dev":read(ROOT/"logs/dev_result.json")};gate=results["dev"]["passes"]
    if not (ROOT/"development_decision.json").exists():
        js(ROOT/"development_decision.json",{"utc":utc(),"open_confirmation":gate,"seal":seal,"dev_sha256":hx(ROOT/"logs/dev_result.json")})
    assert read(ROOT/"development_decision.json")["open_confirmation"]==gate
    if gate:
        for stage in ("confirm_a","confirm_b"):
            assert hx(ROOT/"checkpoint_seal.json")==seal;verify()
            if not (ROOT/"data"/stage).exists():exec_stage("corpus.py",stage)
        for stage in ("confirm_a","confirm_b"):
            if not (ROOT/"logs"/(stage+"_result.json")).exists():exec_stage("worker.py",stage)
            data_ok(stage);results[stage]=read(ROOT/"logs"/(stage+"_result.json"))
    verify();assert hx(ROOT/"checkpoint_seal.json")==seal
    js(ROOT/"results.json",{"splits":results,"both_confirmed":bool(gate and all(results[k]["passes"] for k in ("confirm_a","confirm_b"))),
         "utc":utc(),"elapsed_this_invocation_seconds":time.monotonic()-start})
    roots=("source","acquisition","data","logs","predictions","checkpoints")
    fs=[p for rd in roots for p in (ROOT/rd).rglob("*") if p.is_file()]+[ROOT/f for f in ("protocol.md","model_spec.md","device_probe.json","preanalysis_commitment.json","checkpoint_seal.json","development_decision.json","results.json")]
    js(ROOT/"manifest.json",{"utc":utc(),"files":{p.relative_to(ROOT).as_posix():hx(p) for p in fs}})
    print(utc(),"A04 stage complete; dev gate",gate,flush=True)
if __name__=="__main__":
    try:main()
    except BaseException:print(traceback.format_exc(),flush=True);raise
