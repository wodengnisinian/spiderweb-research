from pathlib import Path
import subprocess,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from io_core import PHASES,R,jsonout,now,read,sha

def run_one(name,file,args):
    dest=R/"logs"/(name+".log");dest.parent.mkdir(exist_ok=True)
    print(now(),"start",name,flush=True)
    with dest.open("xb") as f:
        result=subprocess.run([sys.executable,"-I","-B","-u","-X","utf8",str(R/"source"/file),*args],
                            cwd=R,stdout=f,stderr=subprocess.STDOUT,timeout=5400)
    print("\n".join(dest.read_text(encoding="utf8",errors="replace").splitlines()[-8:]),flush=True)
    if result.returncode:raise RuntimeError(f"{name} failed {result.returncode}")
    print(now(),"end",name,flush=True)
def collect(s):run_one("acquire_"+s,"collect.py",[s,"formal"])
def rank(s):run_one("rank_"+s,"worker.py",["rank",s])
def assess(s):run_one("assess_"+s,"assessment.py",[s])
def main(mode):
    registration=read(R/"registration.json")
    assert all(sha(R/k)==v for k,v in registration["files"].items())
    if mode=="dev":
        assert not any((R/"acquisition/packages"/(s+".jsonl.gz")).exists() for s in PHASES[3:])
        run_one("numerical","worker.py",["selftest"])
        for s in PHASES[:2]:collect(s)
        run_one("train","worker.py",["train"])
        collect("dev");rank("dev");assess("dev")
        if read(R/"results/dev.json")["gate"]["pass"]:
            jsonout(R/"confirmation_request.json",{"utc":now(),"decision":sha(R/"results/dev.json")})
            print("confirmation data release requested",flush=True)
            return
        done=["dev"]
    elif mode=="confirm":
        assert read(R/"results/dev.json")["gate"]["pass"] and (R/"confirmation_request.json").is_file()
        for s in PHASES[3:]:collect(s)
        for s in PHASES[3:]:rank(s)
        for s in PHASES[3:]:assess(s)
        done=list(PHASES[2:])
    else:raise ValueError(mode)
    gates={s:read(R/("results/"+s+".json"))["gate"]["pass"] for s in done}
    jsonout(R/"decision.json",{"utc":now(),"stages":gates,"confirmation_opened":len(done)==3,
               "supported_in_round":len(done)==3 and all(gates.values()),"protocol_seal":sha(R/"registration.json")})
    catalog={p.relative_to(R).as_posix():sha(p) for p in sorted(R.rglob("*")) if p.is_file() and not (p.parent==R and p.suffix in (".log",".exit"))}
    jsonout(R/"manifest.json",{"utc":now(),"files":catalog})
    print("sealed",gates,len(catalog),flush=True)
if __name__=="__main__":main(sys.argv[1])
