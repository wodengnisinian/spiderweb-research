"""Orchestrate a single prospectively gated A03 run; preserve failed stages."""
import datetime,hashlib,json,os,subprocess,sys,time,traceback
from pathlib import Path
SRC=Path(__file__).resolve().parent;ROOT=SRC.parent
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def hx(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        while b:=f.read(262144):h.update(b)
    return h.hexdigest()
def write(p,value):
    with p.open("x",encoding="utf8") as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)
def rd(p):
    with p.open(encoding="utf8") as f:return json.load(f)
def lock():
    return {p.relative_to(ROOT).as_posix():hx(p) for p in [ROOT/"protocol.md",*SRC.glob("*.py")]}
def job(file,arg):
    print(utc(),"starting",file,arg,flush=True)
    subprocess.run([sys.executable,"-I","-B","-u","-X","utf8",str(SRC/file),arg],check=True,cwd=ROOT)
def confirm_data(group):
    data=ROOT/"data"/group
    receipt=rd(ROOT/"acquisition"/(group+"_receipt.json"))
    assert hx(data/"inputs.jsonl")==receipt["inputs_sha256"] and hx(data/"labels.jsonl")==receipt["labels_sha256"]
def run():
    t=time.monotonic()
    assert sys.flags.isolated and sys.dont_write_bytecode
    code=rd(ROOT/"preanalysis_commitment.json")["files"];assert code==lock()
    collec=rd(ROOT/"acquisition/collection_registration.json")
    assert collec["protocol"]==code["protocol.md"] and collec["collector"]==code["source/collect.py"]
    assert not any((ROOT/p).exists() for p in ("checkpoints","logs","predictions","data/dev","data/confirm_1","data/confirm_2"))
    (ROOT/"logs").mkdir();(ROOT/"predictions").mkdir()
    confirm_data("fit");job("run.py","fit")
    seal=hx(ROOT/"checkpoint_seal.json")
    job("collect.py","dev");job("run.py","dev")
    confirm_data("dev")
    result={"dev":rd(ROOT/"logs/dev_result.json")}
    gate=result["dev"]["passes_registered_gate"]
    write(ROOT/"development_decision.json",{"utc":utc(),"open_confirmation":gate,"sealed_models":seal,"dev_result_sha256":hx(ROOT/"logs/dev_result.json")})
    if gate:
        for group in ("confirm_1","confirm_2"):
            assert hx(ROOT/"checkpoint_seal.json")==seal and lock()==code
            job("collect.py",group)
        for group in ("confirm_1","confirm_2"):
            job("run.py",group);confirm_data(group)
            result[group]=rd(ROOT/"logs"/(group+"_result.json"))
    assert hx(ROOT/"checkpoint_seal.json")==seal and lock()==code
    write(ROOT/"results.json",{"splits":result,"both_confirmed":bool(gate and all(result[k]["passes_registered_gate"] for k in ("confirm_1","confirm_2"))),"utc":utc(),"seconds":time.monotonic()-t})
    manifest={p.relative_to(ROOT).as_posix():hx(p) for p in sorted(ROOT.rglob("*")) if p.is_file() and p.name not in ("formal.log","formal.exit","manifest.json")}
    write(ROOT/"manifest.json",{"utc":utc(),"files":manifest})
    print(utc(),"A03 complete; development qualified",gate,flush=True)
if __name__=="__main__":
    try:run()
    except BaseException:
        print(traceback.format_exc(),flush=True);raise
