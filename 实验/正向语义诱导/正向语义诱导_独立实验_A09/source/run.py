from pathlib import Path
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from library import R,STAGES,now,read,sha,store

def call(tag,script,args):
    p=R/"logs"/(tag+".log")
    p.parent.mkdir(exist_ok=True)
    print(now(),"start",tag,flush=True)
    with p.open("xb") as out:
        rc=subprocess.run([sys.executable,"-I","-B","-u",str(R/"source"/script),*args],cwd=R,stdout=out,stderr=subprocess.STDOUT,timeout=5400).returncode
    print("\n".join(p.read_text(encoding="utf8",errors="replace").splitlines()[-7:]),flush=True)
    if rc:raise RuntimeError(f"{tag} failed {rc}")
    print(now(),"end",tag,flush=True)
def acquire(s):call("acquire_"+s,"collect.py",[s])
def rank(s):call("rank_"+s,"process.py",["rank",s])
def assess(s):call("score_"+s,"score.py",[s])
def main(mode):
    assert all(sha(R/f)==h for f,h in read(R/"protocol_seal.json")["files"].items())
    if mode=="dev":
        assert all(not (R/"acquisition/packages"/(s+".json.gz")).exists() for s in STAGES[3:])
        call("math","process.py",["check"])
        for s in STAGES[:2]:acquire(s)
        call("train","process.py",["train"])
        acquire("dev")
        rank("dev")
        assess("dev")
        if read(R/"results/dev.json")["gate"]["pass"]:
            store(R/"confirmation_requested.json",{"utc":now(),"dev_hash":sha(R/"results/dev.json")})
            print("awaiting independently packaged confirmation domains",flush=True)
            return
        done=["dev"]
    elif mode=="confirm":
        assert (R/"confirmation_requested.json").is_file() and read(R/"results/dev.json")["gate"]["pass"]
        for s in STAGES[3:]:acquire(s)
        for s in STAGES[3:]:rank(s)
        for s in STAGES[3:]:assess(s)
        done=list(STAGES[2:])
    else:raise ValueError(mode)
    gates={s:read(R/("results/"+s+".json"))["gate"]["pass"] for s in done}
    store(R/"decision.json",{"utc":now(),"gates":gates,"confirmed":len(done)==3 and all(gates.values()),
        "confirmation_opened":len(done)==3,"protocol_hash":sha(R/"protocol_seal.json")})
    files={f.relative_to(R).as_posix():sha(f) for f in sorted(R.rglob("*")) if f.is_file() and not (f.parent==R and f.suffix in (".log",".exit"))}
    store(R/"manifest.json",{"utc":now(),"files":files})
    print("sealed",gates,len(files),flush=True)
if __name__=="__main__":main(sys.argv[1])
