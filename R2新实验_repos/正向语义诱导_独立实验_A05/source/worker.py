"""Independent training and blind assessment from explicit inputs in the A05 directory."""
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent.parent
SRC=ROOT/"source"
sys.path.insert(0,str(SRC))
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
for key,sub in (("TORCH_HOME","torch"),("XDG_CACHE_HOME","xdg"),("CUDA_CACHE_PATH","cuda"),("TRITON_CACHE_DIR","triton"),("TORCHINDUCTOR_CACHE_DIR","inductor")):
    os.environ[key]=str(ROOT/"runtime_cache"/sub)
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
import datetime
import gzip
import hashlib
import json
import tempfile
import time
import numpy as np
import torch
from features import pack,prefix,training_targets
from ranker import ARMS,METHODS,MODES,SEEDS,Ranker,numeric_checks,objective
from scoring import assess

stage=sys.argv[1]
revealed=False
paths=set()
denied=[]

def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()
def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        while part:=f.read(262144):
            h.update(part)
    return h.hexdigest()
def read(path):
    with path.open(encoding="utf8") as f:
        return json.load(f)
def save(path,obj):
    temp=path.with_name(path.name+".new."+str(os.getpid()))
    if path.exists():
        assert read(path)==obj,path.name
        return
    with temp.open("w",encoding="utf8") as f:
        json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False)
    os.replace(temp,path)
def rows(path):
    with path.open(encoding="utf8") as f:
        return [json.loads(l) for l in f]
def commitment():
    locked=read(ROOT/"preanalysis_commitment.json")["files"]
    assert all(digest(ROOT/p)==checksum for p,checksum in locked.items())
    return digest(ROOT/"preanalysis_commitment.json")
def audit(event,args):
    if event in ("socket.connect","socket.bind","subprocess.Popen","os.system","os.posix_spawn"):
        denied.append(event)
        raise PermissionError(event)
    if event!="open" or not isinstance(args[0],(str,bytes,os.PathLike)):
        return
    p=Path(os.fsdecode(args[0])).resolve()
    if ROOT in p.parents:
        rel=p.relative_to(ROOT)
        parts=rel.parts
        forbidden=(parts[0]=="acquisition" or (parts[0]=="data" and (stage=="preflight" or parts[1]!=stage))
                   or (parts[0]=="data" and p.name=="labels.jsonl" and stage!="fit" and not revealed))
        if forbidden:
            denied.append(rel.as_posix())
            raise PermissionError("outside stage: "+rel.as_posix())
        paths.add(rel.as_posix())
        return
    libs=(Path(sys.base_prefix).resolve(),Path(sys.prefix).resolve(),Path("/usr/lib"),Path("/usr/local/cuda"),
          Path("/proc"),Path("/sys"),Path("/dev"),Path("/usr/share/zoneinfo"))
    if p.as_posix() not in ("/etc/ld.so.cache","/etc/localtime") and not any(p==v or v in p.parents for v in libs):
        denied.append(str(p))
        raise PermissionError("outside A05: "+str(p))

def seed_it(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
def weight_hash(model):
    h=hashlib.sha256()
    for name,val in model.state_dict().items():
        h.update(name.encode("utf8"))
        h.update(val.detach().cpu().numpy().tobytes())
    return h.hexdigest()
def preflight(device):
    seed_it(663767)
    checks=numeric_checks()
    toy={"paragraphs":["A lantern rested near the shelf. "*20,"The clock counted nine numbered disks. "*12,
                       "A blue door opened. "*8],"queries":["Where did the lantern rest","What did the clock count","Which door was open"]}
    lab={"gold":[0,1,2],"answer_ranges":[[[26,31]],[[18,22]],[[2,6]]]}
    b=pack(toy,device)
    g,local=training_targets(b,lab)
    same=set()
    grads={}
    with tempfile.TemporaryDirectory(dir=ROOT/"runtime_cache") as loc:
        for arm in ARMS:
            seed_it(93935)
            m=Ranker(arm).to(device)
            same.add(weight_hash(m))
            opt=torch.optim.AdamW(m.parameters(),lr=.002,foreach=False)
            loss=objective(m,b,g,local)
            assert torch.isfinite(loss)
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(m.parameters(),5.,error_if_nonfinite=True)
            opt.step()
            grads[arm]=float(norm)
            assert grads[arm]>0
            with torch.no_grad():
                before=m(b)
                assert torch.isfinite(before).all()
                if arm=="r2":
                    for mode in MODES:
                        assert torch.isfinite(m(b,mode)).all()
                weights=Path(loc)/(arm+".pt")
                torch.save(m.state_dict(),weights)
                original=m(b).clone()
                m.load_state_dict(torch.load(weights,weights_only=True,map_location=device))
                assert torch.equal(original,m(b))
    assert len(same)==1
    state={"utc":utc(),"unrelated_toy_only":True,"gradient_norm_before_clipping":grads,
           "same_pair_initialization":True,"weights_reload_identical":True,"math":checks,
           "device":str(device),"gpu":torch.cuda.get_device_name(device),"torch":str(torch.__version__),
           "cuda":torch.version.cuda,"parameters":sum(v.numel() for v in m.parameters()),"commitment":commitment()}
    save(ROOT/"preflight_receipt.json",state)
    print(utc(),"A05 preflight passed",state["gpu"],flush=True)

def fit(device):
    start=time.monotonic()
    ck=ROOT/"checkpoints"
    logs=ROOT/"logs"
    ck.mkdir(exist_ok=True)
    locks=commitment()
    assert not (ROOT/"data/dev").exists() and not (ROOT/"checkpoint_seal.json").exists()
    assert read(ROOT/"preflight_receipt.json")["commitment"]==locks
    startfile=logs/"fit_start.json"
    if not startfile.exists():
        save(startfile,{"utc":utc(),"unix":time.time(),"commitment":locks})
    first=read(startfile)["unix"]
    docs=rows(ROOT/"data/fit/inputs.jsonl")
    labels=rows(ROOT/"data/fit/labels.jsonl")
    assert len(docs)>=100 and [d["id"] for d in docs]==[l["id"] for l in labels]
    known=sorted({prefix(q) for d in docs for q in d["queries"]})
    save(ck/"fit_question_openers.json",known)
    packed=[pack(d,device) for d in docs]
    targets=[training_targets(b,l) for b,l in zip(packed,labels,strict=True)]
    inits={}
    for seed in SEEDS:
        for arm in ARMS:
            seed_it(seed)
            model=Ranker(arm).to(device)
            init=weight_hash(model)
            assert inits.setdefault(seed,init)==init
            opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.02,foreach=False)
            file=ck/f"{arm}_{seed}.pt"
            logdir=logs/f"{arm}_{seed}"
            logdir.mkdir(exist_ok=True)
            losses=[]
            since=0
            if file.exists():
                state=torch.load(file,weights_only=True,map_location=device)
                assert (state["arm"],state["seed"],state["commitment"],state["initial"])==(arm,seed,locks,init)
                model.load_state_dict(state["model"])
                opt.load_state_dict(state["opt"])
                since=state["epoch"]
                losses=state["losses"]
                receipt=logdir/f"epoch_{since:02d}.json"
                if not receipt.exists():
                    save(receipt,{"epoch":since,"utc":utc(),"loss":losses[-1],"checkpoint_sha256":digest(file),"recovered":True})
            for ep in range(since,5):
                if time.time()-first>3600:
                    raise RuntimeError("predeclared training budget reached at cached epoch boundary")
                order=np.random.default_rng(seed*773+ep).permutation(len(docs))
                batch_losses=[]
                for j in range(0,len(order),4):
                    selected=order[j:j+4]
                    opt.zero_grad(set_to_none=True)
                    partial=0.
                    for i in selected:
                        loss=objective(model,packed[i],*targets[i])
                        (loss/len(selected)).backward()
                        partial=partial+loss.detach()
                    grad=torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
                    opt.step()
                    batch_losses.append(float(partial/len(selected)))
                losses.append(float(np.mean(batch_losses)))
                assert np.isfinite(losses[-1])
                pending=file.with_suffix(".saving")
                torch.save({"arm":arm,"seed":seed,"epoch":ep+1,"commitment":locks,"initial":init,
                            "model":model.state_dict(),"opt":opt.state_dict(),"losses":losses},pending)
                os.replace(pending,file)
                save(logdir/f"epoch_{ep+1:02d}.json",{"utc":utc(),"epoch":ep+1,"loss":losses[-1],"checkpoint_sha256":digest(file)})
            model.eval()
            with torch.no_grad():
                before=model(packed[0]).clone()
                state=torch.load(file,weights_only=True,map_location=device)
                assert state["epoch"]==5
                model.load_state_dict(state["model"])
                assert torch.equal(before,model(packed[0]))
            finished=logdir/"finished.json"
            if not finished.exists():
                save(finished,{"utc":utc(),"identical_after_reload":True,"initial_sha256":init,
                               "parameters":sum(v.numel() for v in model.parameters())})
            print(utc(),"checkpoint",seed,arm,round(time.monotonic()-start,1),flush=True)
    commitment()
    save(ROOT/"checkpoint_seal.json",{"utc":utc(),"commitment":locks,"gpu":torch.cuda.get_device_name(device),
         "articles":len(docs),"queries":sum(len(d["queries"]) for d in docs),"fit_seconds":time.time()-first,
         "peak_gib":torch.cuda.max_memory_allocated(device)/2**30,"seeds":SEEDS,"initial_hash":inits,
         "files":{p.name:digest(p) for p in ck.iterdir() if p.is_file()},
         "train_sha256":{p.name:digest(p) for p in (ROOT/"data/fit").iterdir() if p.is_file()}})

def write_ranks(dest,docs,packed,model,mode):
    if dest.exists():
        return digest(dest)
    temp=dest.with_suffix(".writing")
    with gzip.open(temp,"wt",encoding="utf8") as f,torch.no_grad():
        for doc,b in zip(docs,packed,strict=True):
            scores=b["bm"] if model is None else model(b,mode)
            v=scores.detach().cpu().numpy()
            assert np.isfinite(v).all()
            order=np.argsort(-v,axis=1,kind="stable")
            f.write(json.dumps({"id":doc["id"],"rank":order.tolist()},separators=(",",":"))+"\n")
    os.replace(temp,dest)
    return digest(dest)

def timing(model,packed):
    values=[]
    with torch.no_grad():
        for b in packed[:12]:
            model(b)
            torch.cuda.synchronize()
            times=[]
            for _ in range(3):
                start=time.perf_counter_ns()
                model(b)
                torch.cuda.synchronize()
                times.append((time.perf_counter_ns()-start)/1.e6/len(b["bm"]))
            values.append(float(np.median(times)))
    return values

def evaluate(device):
    global revealed
    seal=read(ROOT/"checkpoint_seal.json")
    assert seal["commitment"]==commitment()
    ck=ROOT/"checkpoints"
    assert all(digest(ck/p)==h for p,h in seal["files"].items())
    folder=ROOT/"data"/stage
    pred=ROOT/"predictions"
    docs=rows(folder/"inputs.jsonl")
    known=set(read(ck/"fit_question_openers.json"))
    packed=[pack(d,device) for d in docs]
    rankings={}
    costs={}
    for seed in SEEDS:
        for arm in ARMS:
            model=Ranker(arm).to(device).eval()
            loaded=torch.load(ck/f"{arm}_{seed}.pt",weights_only=True,map_location=device)
            model.load_state_dict(loaded["model"])
            if seed==SEEDS[0] and arm in ("r2","maxsim"):
                costs[arm]=timing(model,packed)
            choices=[(arm,"")]+([("r2_"+m,m) for m in MODES] if arm=="r2" else [])
            for name,mode in choices:
                dst=pred/f"{stage}_{name}_{seed}.jsonl.gz"
                rankings[dst.name]=write_ranks(dst,docs,packed,model,mode)
        dst=pred/f"{stage}_bm25_{seed}.jsonl.gz"
        rankings[dst.name]=write_ranks(dst,docs,packed,None,"")
    lock=pred/(stage+"_before_labels.json")
    contents={"rank_sha256":rankings,"inputs_sha256":digest(folder/"inputs.jsonl"),
              "checkpoint_seal_sha256":digest(ROOT/"checkpoint_seal.json"),"labels_unopened":True}
    if lock.exists():
        assert all(read(lock)[k]==v for k,v in contents.items())
    else:
        save(lock,dict(utc=utc(),**contents))
    assert not revealed
    revealed=True
    labels=rows(folder/"labels.jsonl")
    resources={"fit_seconds":seal["fit_seconds"],"peak_gib":max(seal["peak_gib"],torch.cuda.max_memory_allocated(device)/2**30),
               "timing_ms_per_query":costs,"r2_query_ms":float(np.median(costs["r2"])) if docs else 0.,
               "r2_over_maxsim_latency":float(np.median(np.asarray(costs["r2"])/np.maximum(costs["maxsim"],1.e-9))) if docs else 0.}
    result=assess(ROOT,stage,docs,labels,known,resources)
    save(ROOT/"logs"/(stage+"_result.json"),result)
    print(utc(),stage,"decision",result["passes"],flush=True)

def main():
    assert sys.flags.isolated and sys.dont_write_bytecode and stage in ("preflight","fit","dev","confirm_a","confirm_b")
    for name in ("runtime_cache","logs","predictions"):
        (ROOT/name).mkdir(exist_ok=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    assert torch.cuda.is_available()
    device=torch.device("cuda")
    seed_it(8881)
    scratch=torch.nn.Linear(2,2).to(device)
    opt=torch.optim.AdamW(scratch.parameters(),foreach=False)
    scratch(torch.ones(1,2,device=device)).sum().backward()
    opt.step()
    del opt,scratch
    torch.cuda.reset_peak_memory_stats(device)
    sys.addaudithook(audit)
    commitment()
    if stage=="preflight":
        preflight(device)
    elif stage=="fit":
        fit(device)
    else:
        evaluate(device)
    assert not denied
    save(ROOT/"logs"/(stage+"_access.json"),{"utc":utc(),"stage":stage,"opened":sorted(paths),"denied":denied})
if __name__=="__main__":
    main()
