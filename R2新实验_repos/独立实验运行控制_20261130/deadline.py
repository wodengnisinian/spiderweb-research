"""One-shot UTC deadline for this SpiderWeb experiment series on the compute host."""
import contextlib
import datetime as dt
import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

BASE=Path(__file__).resolve().parent
LIMIT=dt.datetime(2026,11,30,16,0,tzinfo=dt.timezone.utc).timestamp()
ALLOWED=re.compile(r"/tmp/spiderweb_prospective_20261130_A\d{2,3}_[0-9a-f]{8,16}")
def now():return dt.datetime.now(dt.timezone.utc).isoformat()
def put(p,x):
    tmp=p.with_name("."+p.name+"."+uuid.uuid4().hex)
    with tmp.open("x",encoding="utf8") as f:
        json.dump(x,f,ensure_ascii=False,indent=2);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)
@contextlib.contextmanager
def lock(base):
    with (base/"lock").open("a+") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        try:yield
        finally:fcntl.flock(f,fcntl.LOCK_UN)
def process_record(pid):
    try:
        tail=Path("/proc",str(pid),"stat").read_text().rsplit(")",1)[1].split()
        return {"state":tail[0],"group":int(tail[2]),"session":int(tail[3]),"start_ticks":int(tail[19])}
    except (FileNotFoundError,ProcessLookupError):return None
def same_group(record):
    ident=process_record(record["leader"])
    return bool(ident and ident["group"]==record["leader"] and ident["session"]==record["leader"] and ident["start_ticks"]==record["start_ticks"] and ident["state"]!="Z")
def stopped(base,limit):
    return time.time()>=limit or (base/"paused.json").exists() or (base/"completed_evidence.json").exists()
def start(base,limit,work,label,argv,testing=False):
    work=Path(work).resolve()
    if not testing:
        if not ALLOWED.fullmatch(work.as_posix()) or not work.is_dir():raise ValueError("unregistered experiment directory")
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}",label):raise ValueError("bad stage label")
    (base/"jobs").mkdir(exist_ok=True)
    with lock(base):
        if stopped(base,limit):raise RuntimeError("deadline or completion reached; launch refused")
        token=uuid.uuid4().hex
        child=subprocess.Popen(argv,cwd=work,start_new_session=True)
        ident=process_record(child.pid)
        if not ident or ident["group"]!=child.pid or ident["session"]!=child.pid:
            child.terminate();child.wait();raise RuntimeError("could not establish a private session")
        record={"id":token,"workdir":str(work),"label":label,"leader":child.pid,"start_ticks":ident["start_ticks"],
                "started_utc":now(),"state":"running","cutoff_utc":dt.datetime.fromtimestamp(limit,dt.timezone.utc).isoformat()}
        job=base/"jobs"/(token+".json");put(job,record)
    return child,job,record
def freeze(base,limit):
    with lock(base):
        if time.time()<limit:raise RuntimeError("cannot pause before the user-specified time")
        if (base/"completed_evidence.json").exists():
            result={"utc":now(),"state":"already_completed"}
            put(base/"deadline_observation.json",result);return result
        if (base/"paused.json").exists():return json.loads((base/"paused.json").read_text())
        affected=[]
        for path in sorted((base/"jobs").glob("*.json")):
            r=json.loads(path.read_text())
            if r["state"]=="running" and same_group(r):
                try:os.killpg(r["leader"],signal.SIGSTOP)
                except ProcessLookupError:continue
                r["state"]="paused";r["paused_utc"]=now();put(path,r)
                affected.append({"id":r["id"],"label":r["label"],"leader":r["leader"]})
        result={"utc":now(),"state":"paused","cutoff_utc":dt.datetime.fromtimestamp(limit,dt.timezone.utc).isoformat(),
                "affected_own_job_groups":affected,"policy":"refuse new launches until explicit user resumption"}
        put(base/"paused.json",result);return result
def watch(base,limit):
    (base/"jobs").mkdir(exist_ok=True)
    put(base/"watcher.json",{"pid":os.getpid(),"started_utc":now(),"cutoff_utc":dt.datetime.fromtimestamp(limit,dt.timezone.utc).isoformat()})
    while (remaining:=limit-time.time())>0:
        if (base/"completed_evidence.json").exists():return
        time.sleep(min(30,remaining))
    print(json.dumps(freeze(base,limit)),flush=True)
def run(work,label,argv):
    child,job,r=start(BASE,LIMIT,work,label,argv)
    while child.poll() is None:
        if time.time()>=LIMIT:
            freeze(BASE,LIMIT)
            # The child is parked in its own session and retains memory and on-disk checkpoints.
            if same_group(r):
                print(json.dumps({"state":"paused","leader":child.pid,"job":r["id"]}),flush=True)
                return 75
        time.sleep(min(.5,max(.02,LIMIT-time.time())))
    with lock(BASE):
        rec=json.loads(job.read_text())
        if rec["state"]=="running":
            rec.update(state="finished",exit=child.returncode,ended_utc=now());put(job,rec)
    return child.returncode
def health():
    meta=json.loads((BASE/"watcher.json").read_text()) if (BASE/"watcher.json").exists() else {}
    return {"utc":now(),"cutoff_utc":dt.datetime.fromtimestamp(LIMIT,dt.timezone.utc).isoformat(),"watcher":meta,
            "watcher_process":process_record(meta["pid"]) if meta else None,"paused":(BASE/"paused.json").exists(),
            "completed":(BASE/"completed_evidence.json").exists(),
            "jobs":[json.loads(p.read_text()) for p in sorted((BASE/"jobs").glob("*.json"))]}
def test():
    with tempfile.TemporaryDirectory(prefix="spiderweb_guard_selftest_") as td:
        p=Path(td);limit=time.time()+.65
        child,_,rec=start(p,limit,p,"selftest",[sys.executable,"-I","-c","import time; time.sleep(10)"],True)
        try:
            try:freeze(p,limit)
            except RuntimeError:pass
            else:raise AssertionError("early pause")
            while time.time()<limit:time.sleep(.01)
            got=freeze(p,limit);time.sleep(.08)
            assert got["affected_own_job_groups"][0]["leader"]==child.pid and process_record(child.pid)["state"] in ("T","t")
            try:start(p,limit,p,"denied",[sys.executable,"-V"],True)
            except RuntimeError:pass
            else:raise AssertionError("accepted late launch")
            return {"before_deadline_runs":True,"no_early_pause":True,"deadline_stops_own_group":True,"late_launch_refused":True}
        finally:
            if same_group(rec):
                os.killpg(child.pid,signal.SIGCONT);child.terminate()
            child.wait(timeout=5)
if __name__=="__main__":
    a=sys.argv[1]
    if a=="watch":watch(BASE,LIMIT)
    elif a=="run":sys.exit(run(sys.argv[2],sys.argv[3],sys.argv[4:]))
    elif a=="health":print(json.dumps(health()))
    elif a=="selftest":print(json.dumps(test()))
    else:raise ValueError(a)
