"""Run one frozen A06 study under its deadline-controlled POSIX session."""
import datetime,hashlib,json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def hx(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        while x:=f.read(262144):h.update(x)
    return h.hexdigest()
def read(p):
    with p.open(encoding="utf8") as f:return json.load(f)
def save(p,v):
    assert not p.exists()
    tmp=p.with_name(p.name+".pending")
    with tmp.open("w",encoding="utf8") as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)
    os.replace(tmp,p)
def ready():
    f=ROOT/"preanalysis_commitment.json";assert all(hx(ROOT/p)==h for p,h in read(f)["files"].items());return hx(f)
def run(script,stage):
    ready();print(utc(),stage,script,flush=True)
    exe=sys.executable if script=="worker.py" else "/usr/bin/python3"
    subprocess.run([exe,"-I","-B","-u","-X","utf8",str(ROOT/"source"/script),stage],check=True,cwd=ROOT)
def data(stage):
    f=ROOT/"acquisition"/(stage+"_receipt.json")
    if not f.exists():run("corpus.py",stage)
    rc=read(f)
    assert all(hx(ROOT/"data"/stage/(k+".jsonl"))==rc[k+"_sha256"] for k in ("inputs","labels"))
def main():
    lock=ready();assert sys.flags.isolated and sys.dont_write_bytecode
    if not (ROOT/"preflight_receipt.json").exists():run("worker.py","preflight")
    assert read(ROOT/"preflight_receipt.json")["registration"]==lock
    data("fit")
    if not (ROOT/"checkpoint_seal.json").exists():run("worker.py","fit")
    seal=hx(ROOT/"checkpoint_seal.json")
    data("dev")
    if not (ROOT/"logs/dev_result.json").exists():run("worker.py","dev")
    stats={"dev":read(ROOT/"logs/dev_result.json")};gate=stats["dev"]["passes"]
    decision=ROOT/"development_decision.json"
    if not decision.exists():save(decision,{"utc":utc(),"open_confirmation":gate,"seal":seal,"dev_sha":hx(ROOT/"logs/dev_result.json")})
    assert read(decision)["open_confirmation"]==gate
    if gate:
        for k in ("confirm_a","confirm_b"):data(k)
        for k in ("confirm_a","confirm_b"):
            assert hx(ROOT/"checkpoint_seal.json")==seal and ready()==lock
            if not (ROOT/"logs"/(k+"_result.json")).exists():run("worker.py",k)
            stats[k]=read(ROOT/"logs"/(k+"_result.json"))
    assert hx(ROOT/"checkpoint_seal.json")==seal and ready()==lock
    complete=bool(gate and all(stats[k]["passes"] for k in ("confirm_a","confirm_b")))
    save(ROOT/"results.json",{"utc":utc(),"both_confirmed":complete,"stages":stats})
    files=[p for folder in ("source","data","acquisition","checkpoints","logs","predictions") for p in (ROOT/folder).rglob("*") if p.is_file()]
    files.extend(ROOT/p for p in ("protocol.md","preanalysis_commitment.json","preflight_receipt.json","checkpoint_seal.json","development_decision.json","results.json"))
    save(ROOT/"manifest.json",{"utc":utc(),"files":{p.relative_to(ROOT).as_posix():hx(p) for p in files}})
    print(utc(),"A06 complete",gate,complete,flush=True)
if __name__=="__main__":main()
