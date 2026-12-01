"""One-shot A01 runner. Launch with Python -I -B. Never resumes from another experiment."""
import os
for variable in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[variable]="1"
import csv
import hashlib
import json
import platform
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
SOURCE=Path(__file__).resolve().parent
ROOT=SOURCE.parent
sys.path.insert(0,str(SOURCE))
wheel_dir=ROOT.with_name(ROOT.name+"_lib")/"packages"
if wheel_dir.is_dir(): sys.path.insert(1,str(wheel_dir))
import numpy as np
from corpus import audit,dumpx,generate,read
from model import ARMS,SEEDS,encode,fit_vocab,selfcheck,batch,forward,train,initial
from assessment import assess

def now(): return datetime.now(timezone.utc).isoformat()
def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        while True:
            block=f.read(262144)
            if not block: break
            h.update(block)
    return h.hexdigest()
def hashes(paths):
    return {x.relative_to(ROOT).as_posix():sha(x) for x in sorted(paths)}
def source_hashes():
    return hashes([ROOT/"protocol.md",*SOURCE.glob("*.py")])
def report(name,info):
    dumpx(ROOT/name,info)
def line(text):
    print(now(),text,flush=True)

STAGE="init"
LIB=Path(np.__file__).resolve().parent
runtime_roots=[Path(sys.base_prefix).resolve()/"lib",Path(sys.prefix).resolve()/"lib",LIB,LIB.parent/"numpy.libs"]
if os.name=="nt": runtime_roots+=[Path(sys.base_prefix).resolve()/"DLLs"]
if wheel_dir.is_dir(): runtime_roots.append(wheel_dir)
opens=set()
blocked=[]
def inside(path,base):
    return path==base or base in path.parents
def guard(event,args):
    if event in ("socket.connect","socket.bind","subprocess.Popen","os.system","os.posix_spawn"):
        blocked.append(event)
        raise PermissionError("Runtime isolation denied "+event)
    if event!="open" or not isinstance(args[0],(str,bytes,os.PathLike)): return
    path=Path(os.fsdecode(args[0])).resolve()
    if inside(path,ROOT):
        rel=path.relative_to(ROOT).as_posix()
        if STAGE=="train" and rel.startswith(("data/dev/","data/confirm_","predictions/")):
            blocked.append(rel); raise PermissionError("Held-out data forbidden during fitting")
        opens.add(rel)
    elif path.as_posix() in ("/dev/null","/dev/urandom","/etc/localtime") or any(inside(path,p) for p in runtime_roots):
        opens.add("runtime/"+path.as_posix())
    else:
        blocked.append(str(path)); raise PermissionError("Input outside the new root and runtime: "+str(path))

def lock_matches(lock):
    assert source_hashes()==lock, "registered input changed"

def run():
    global STAGE
    assert sys.flags.isolated and sys.dont_write_bytecode
    assert not any((ROOT/p).exists() for p in ("data","checkpoints","registration.json","results.json"))
    t0=time.monotonic()
    if os.name=="posix":
        import resource
        resource.setrlimit(resource.RLIMIT_CPU,(7200,7200))
        resource.setrlimit(resource.RLIMIT_AS,(2*1024**3,2*1024**3))
    sys.addaudithook(guard)
    registration=source_hashes()
    report("registration.json",{"registered_utc":now(),"sources":registration,"isolated_python":True,
          "numpy":np.__version__,"python":sys.version,"executable":sys.executable,"host":platform.node(),
          "machine":platform.machine(),"system":sys.platform,"threads":1,
          "algorithm":"conditional smooth conjunction A01","fresh_training":True,"weight_inputs":[],
          "external_data_inputs":[],"seeds":SEEDS,"epochs":12,"batch_docs":16,"learning_rate":.008,
          "resource_limit_seconds":7200,"resource_limit_bytes":2*1024**3,
          "permitted_library_roots":[str(p) for p in runtime_roots]})
    line("Registered protocol and source before generating any data")
    for name in ("checkpoints","logs","predictions"):
        (ROOT/name).mkdir()
    report("logs/numerical_checks.json", selfcheck())
    generate("train")
    STAGE="train"
    tr=read("train")
    vocab=fit_vocab(tr)
    report("checkpoints/vocabulary.json",vocab)
    enc=encode(tr,vocab); gold=np.asarray([y for _,y in tr])
    checks={}
    for seed in SEEDS:
        for arm in ARMS:
            started=time.monotonic()
            p,hist=train(enc,gold,arm,seed)
            file=ROOT/"checkpoints"/(arm+"_"+str(seed)+".npz")
            with file.open("xb") as f: np.savez(f,**p)
            with np.load(file,allow_pickle=False) as weights:
                loaded={k:weights[k] for k in p}
            small=batch(enc,np.arange(4))
            before=forward(p,small,arm)
            np.testing.assert_array_equal(before,forward(loaded,small,arm))
            checks[seed,arm]=loaded
            report("logs/"+arm+"_"+str(seed)+".json",{"seed":seed,"arm":arm,"training_losses":hist,
                 "parameters":sum(x.size for x in p.values()),"seconds":time.monotonic()-started,"reload_exact":True})
            line("checkpoint "+arm+" "+str(seed))
    # Chronology deliberately seals every model before generating or looking at development.
    lock_matches(registration)
    wfiles=list((ROOT/"checkpoints").glob("*"))
    seal={"sealed_utc":now(),"weights":hashes(wfiles),"sources":registration,
          "training_files":hashes((ROOT/"data"/"train").glob("*"))}
    report("checkpoint_seal.json",seal)
    del tr,enc,gold
    STAGE="dev"
    generate("dev"); overlaps=audit(("train","dev"))
    results={}
    results["dev"]=assess("dev",read("dev"),vocab,checks)
    report("dev_result.json",results["dev"])
    devpass=results["dev"]["dev_gate"]
    line("Development qualified: "+str(devpass))
    report("confirmation_decision.json",{"utc":now(),"generate_confirmation":devpass,
           "dev_result_sha256":sha(ROOT/"dev_result.json"),"checkpoint_seal_sha256":sha(ROOT/"checkpoint_seal.json")})
    if devpass:
        STAGE="confirm"
        for split in ("confirm_a","confirm_b"):
            assert hashes(wfiles)==seal["weights"]
            lock_matches(registration)
            generate(split)
        overlaps=audit(("train","dev","confirm_a","confirm_b"))
        for split in ("confirm_a","confirm_b"):
            results[split]=assess(split,read(split),vocab,checks)
            line(split+" preregistered gate: "+str(results[split]["confirmation_gate"]))
    STAGE="archive"
    lock_matches(registration)
    assert hashes(wfiles)==seal["weights"]
    assert hashes((ROOT/"data"/"train").glob("*"))==seal["training_files"]
    assert not blocked
    report("overlap_audit.json",{"between_splits":overlaps,"grammar_verified_all":True,"researcher_has_seen_prior_project_summaries":True})
    report("results.json",{"results":results,"dev_pass":devpass,
           "all_A01_gates_passed":devpass and all(results[k]["confirmation_gate"] for k in ("confirm_a","confirm_b")),
           "total_seconds":time.monotonic()-t0,"completed_utc":now(),
           "sampling_unit":"document","bootstrap_draws":10000,"scope":"controlled synthetic documents only"})
    with (ROOT/"metrics.csv").open("x",encoding="utf-8",newline="") as f:
        w=csv.writer(f); w.writerow(["split","method","top1","recall3","mrr","all_three"])
        for split,rr in results.items():
            for arm,stats in rr["arms"].items():
                w.writerow([split,arm,*stats["all"].values()])
    report("input_access_audit.json",{"guard_started_before_registration":True,"reviewed_scope":"Python open and network/process API audit",
          "all_opened_files_before_manifest":sorted(opens),"blocked":blocked,"external_research_files":[],
          "runtime_library":str(LIB),"sample_generator":"source/corpus.py"})
    line("Execution complete; sealing manifest")
    manifest=hashes(p for p in ROOT.rglob("*") if p.is_file() and p.name not in ("manifest.json","console.log"))
    report("manifest.json",{"utc":now(),"files":manifest,"console_log":"transport-verified separately after process exit"})
if __name__=="__main__":
    try: run()
    except BaseException:
        error=traceback.format_exc()
        print(error,flush=True)
        if not (ROOT/"traceback.txt").exists():
            with (ROOT/"traceback.txt").open("x",encoding="utf-8") as f: f.write(error)
        raise
