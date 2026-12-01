import collections
import os
from pathlib import Path
import sys

from common import ROOT, STAGES

def install(role, stage=None):
    root = os.path.realpath(ROOT)
    source = os.path.realpath(ROOT/"source")
    runtime = tuple(os.path.realpath(p) for p in (sys.base_prefix,sys.prefix,"/usr","/lib","/lib64","/etc","/proc","/sys","/dev"))
    counts = collections.Counter()
    denied = []
    stages = STAGES[:3] if role == "fit" else (stage,) if stage else ()
    allowed = {"source","checkpoints","preanalysis_commitment.json"}
    if role == "predict":
        allowed.add("predictions/"+stage)
    if role == "assess":
        allowed.update(("predictions/"+stage,"results"))
    if role == "check":
        allowed.add("results")
    for s in stages:
        if role in ("fit","predict","assess"):
            allowed.add("data/"+s+"/inputs.jsonl.gz")
        if role in ("fit","assess"):
            allowed.add("data/"+s+"/labels.jsonl.gz")
    writes = {"fit":("checkpoints/",),"predict":("predictions/"+str(stage)+"/",),
              "assess":("results/",),"check":("results/",)}[role]
    def fail(p):
        denied.append(str(p))
        raise PermissionError("phase guard denied "+str(p))
    def hook(event, args):
        if event in ("socket.connect","subprocess.Popen","os.system"):
            fail(event)
        if event != "open" or not isinstance(args[0],(str,bytes,os.PathLike)):
            return
        path = os.path.realpath(os.fsdecode(args[0]))
        writable = isinstance(args[2],int) and (args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC)) != 0
        if path.startswith(root+os.sep):
            rel = os.path.relpath(path,root).replace(os.sep,"/")
            if not any(rel==a or rel.startswith(a+"/") for a in allowed):
                fail(rel)
            if writable and not rel.startswith(writes):
                fail(rel+" (write)")
            counts[rel] += 1
        elif any(path==p or path.startswith(p+os.sep) for p in runtime):
            if writable and not path.startswith("/dev/"):
                fail(path+" (write)")
        else:
            fail(path)
    sys.addaudithook(hook)
    return lambda: {"role":role,"stage":stage,"opened_round_paths":dict(sorted(counts.items())),"denied":denied}
