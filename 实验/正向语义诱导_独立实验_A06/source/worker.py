"""Train sealed checkpoints and freeze every two-evidence ranking before unblinding."""
import os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
SRC=ROOT/"source"
sys.path.insert(0,str(SRC))
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):os.environ[key]="1"
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
for key,folder in (("TORCH_HOME","torch"),("XDG_CACHE_HOME","xdg"),("CUDA_CACHE_PATH","cuda"),("TRITON_CACHE_DIR","triton"),("TORCHINDUCTOR_CACHE_DIR","inductor")):os.environ[key]=str(ROOT/"runtime_cache"/folder)
import datetime,gzip,hashlib,json,time
import numpy as np
import torch
from model import ARMS,SEEDS,METHODS,INTERVENTIONS,Model,criterion,math_checks,opener,pack
from score import report
stage=sys.argv[1]
revealed=False
opened=set()
rejected=[]
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def hx(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        while data:=f.read(262144):h.update(data)
    return h.hexdigest()
def read(p):
    with p.open(encoding="utf8") as f:return json.load(f)
def rows(p):
    with p.open(encoding="utf8") as f:return [json.loads(l) for l in f]
def save(p,v):
    assert not p.exists(),p.name
    tmp=p.with_name(p.name+".saving")
    with tmp.open("w",encoding="utf8") as f:json.dump(v,f,indent=2,ensure_ascii=False,allow_nan=False)
    os.replace(tmp,p)
def locked():
    p=ROOT/"preanalysis_commitment.json"
    assert all(hx(ROOT/k)==v for k,v in read(p)["files"].items())
    return hx(p)
def rng(s):torch.manual_seed(s);torch.cuda.manual_seed_all(s)
def fingerprint(m):
    h=hashlib.sha256()
    for k,v in m.state_dict().items():
        h.update(k.encode());h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()
def audit(event,args):
    if event in ("socket.connect","socket.bind","os.system","subprocess.Popen","os.posix_spawn"):
        rejected.append(event);raise PermissionError(event)
    if event!="open" or not isinstance(args[0],(str,bytes,os.PathLike)):return
    p=Path(os.fsdecode(args[0])).resolve()
    if ROOT in p.parents:
        r=p.relative_to(ROOT);parts=r.parts
        forbidden=(parts[0]=="acquisition" or (parts[0]=="data" and (stage=="preflight" or parts[1]!=stage
                   or (p.name=="labels.jsonl" and stage!="fit" and not revealed))))
        if forbidden:
            rejected.append(r.as_posix());raise PermissionError("outside authorized stage")
        opened.add(r.as_posix());return
    libs=(Path(sys.prefix).resolve(),Path(sys.base_prefix).resolve(),Path("/usr/lib"),Path("/usr/local/cuda"),Path("/dev"),Path("/proc"),Path("/sys"),Path("/usr/share/zoneinfo"))
    if str(p) not in ("/etc/localtime","/etc/ld.so.cache") and not any(p==r or r in p.parents for r in libs):
        rejected.append(str(p));raise PermissionError("outside A06")
def preflight(dev):
    checks=math_checks()
    d={"sentences":["Lamps light the stage.","The usher collects tickets.","A clock rings twice.","Wood chairs fill the hall."],
       "queries":["What illuminates the hall and sounds twice?","Who collects tickets and where do guests sit?"]}
    b=pack(d,dev);g=torch.tensor([[0,2],[1,3]],device=dev)
    init=set();grad={}
    for arm in ARMS:
        rng(98213);m=Model(arm).to(dev);init.add(fingerprint(m))
        opt=torch.optim.AdamW(m.parameters(),foreach=False)
        loss=criterion(m,b,g);swapped=criterion(m,b,g.flip(1))
        assert torch.allclose(loss,swapped,atol=1.e-6)
        loss.backward()
        n=torch.nn.utils.clip_grad_norm_(m.parameters(),5.,error_if_nonfinite=True)
        assert float(n)>0;grad[arm]=float(n)
        opt.step()
        move=[2,0,3,1]
        tmp=pack({"sentences":[d["sentences"][i] for i in move],"queries":d["queries"]},dev)
        with torch.no_grad():
            assert torch.allclose(m(tmp),m(b)[:,move],atol=2.e-5)
            for mode in INTERVENTIONS:assert torch.isfinite(m(b,mode)).all()
    assert len(init)==1
    save(ROOT/"preflight_receipt.json",{"utc":utc(),"math":checks,"same_initialization":True,"gradients":grad,
         "toy_label_swap_and_node_permutation_checked":True,"gpu":torch.cuda.get_device_name(dev),"torch":str(torch.__version__),"registration":locked()})
    print(utc(),"preflight passed",flush=True)

def fit(dev):
    lock=locked()
    assert not (ROOT/"data/dev").exists()
    docs=rows(ROOT/"data/fit/inputs.jsonl");labs=rows(ROOT/"data/fit/labels.jsonl")
    assert len(docs)>=20 and sum(len(d["queries"]) for d in docs)>=100 and [d["id"] for d in docs]==[l["id"] for l in labs]
    ck=ROOT/"checkpoints";logs=ROOT/"logs"
    op=ck/"openers.json"
    if not op.exists():save(op,sorted({opener(q) for d in docs for q in d["queries"]}))
    timing=logs/"fit_start.json"
    if not timing.exists():save(timing,{"utc":utc(),"unix":time.time(),"lock":lock})
    start=read(timing)["unix"]
    batches=[pack(d,dev) for d in docs]
    targets=[torch.tensor(l["gold"],dtype=torch.long,device=dev) for l in labs]
    inits={}
    for seed in SEEDS:
        for arm in ARMS:
            rng(seed);m=Model(arm).to(dev)
            init=fingerprint(m);assert inits.setdefault(seed,init)==init
            opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.02,foreach=False)
            name=f"{arm}_{seed}";file=ck/(name+".pt");log=logs/name;log.mkdir(exist_ok=True)
            since=0;losses=[]
            if file.exists():
                v=torch.load(file,map_location=dev,weights_only=True)
                assert (v["lock"],v["seed"],v["arm"],v["initial"])==(lock,seed,arm,init)
                m.load_state_dict(v["model"]);opt.load_state_dict(v["optimizer"])
                since=v["epoch"];losses=v["losses"]
                epfile=log/f"epoch_{since:02d}.json"
                if not epfile.exists():save(epfile,{"utc":utc(),"epoch":since,"loss":losses[-1],"hash":hx(file),"recovered":True})
            for ep in range(since,8):
                if time.time()-start>2100:raise RuntimeError("predeclared 35-minute budget at an epoch boundary")
                order=np.random.default_rng(seed*1009+ep).permutation(len(docs));tr=[]
                for j in range(0,len(order),4):
                    chosen=order[j:j+4];opt.zero_grad(set_to_none=True);v=0.
                    for k in chosen:
                        loss=criterion(m,batches[k],targets[k])
                        (loss/len(chosen)).backward();v=v+loss.detach()
                    torch.nn.utils.clip_grad_norm_(m.parameters(),5.,error_if_nonfinite=True)
                    opt.step();tr.append(float(v/len(chosen)))
                losses.append(float(np.mean(tr)));assert np.isfinite(losses[-1])
                temp=file.with_suffix(".saving")
                torch.save({"arm":arm,"seed":seed,"epoch":ep+1,"lock":lock,"initial":init,"model":m.state_dict(),
                            "optimizer":opt.state_dict(),"losses":losses},temp);os.replace(temp,file)
                save(log/f"epoch_{ep+1:02d}.json",{"utc":utc(),"epoch":ep+1,"loss":losses[-1],"hash":hx(file)})
            with torch.no_grad():
                z=m(batches[0]).clone();v=torch.load(file,map_location=dev,weights_only=True)
                assert v["epoch"]==8;m.load_state_dict(v["model"]);assert torch.equal(z,m(batches[0]))
            fin=log/"finished.json"
            if not fin.exists():save(fin,{"utc":utc(),"reload_equal":True,"initial":init,"parameters":sum(v.numel() for v in m.parameters())})
            print(utc(),"checkpoint",seed,arm,round(time.time()-start,1),flush=True)
    assert locked()==lock
    save(ROOT/"checkpoint_seal.json",{"utc":utc(),"lock":lock,"files":{f.name:hx(f) for f in ck.iterdir() if f.is_file()},
         "initials":inits,"seeds":SEEDS,"passages":len(docs),"works":len({d["work"] for d in docs}),"queries":sum(len(d["queries"]) for d in docs),
         "fit_seconds":time.time()-start,"peak_gib":torch.cuda.max_memory_allocated(dev)/2**30,"gpu":torch.cuda.get_device_name(dev)})

def emit(dest,model,mode,docs,packed):
    if not dest.exists():
        tmp=dest.with_name(dest.name+".writing")
        with gzip.open(tmp,"wt",encoding="utf8") as f,torch.no_grad():
            for d,b in zip(docs,packed,strict=True):
                s=b["bm"] if model is None else model(b,mode)
                ar=s.cpu().numpy();assert np.isfinite(ar).all()
                order=np.argsort(-ar,axis=1,kind="stable")
                f.write(json.dumps({"id":d["id"],"rank":order.tolist()},separators=(",",":"))+"\n")
        os.replace(tmp,dest)
    return hx(dest)
def evaluate(dev):
    global revealed
    ck=ROOT/"checkpoints";seal=read(ROOT/"checkpoint_seal.json")
    assert seal["lock"]==locked() and all(hx(ck/k)==v for k,v in seal["files"].items())
    sub=ROOT/"data"/stage;docs=rows(sub/"inputs.jsonl");packed=[pack(d,dev) for d in docs]
    known=set(read(ck/"openers.json"));pred=ROOT/"predictions";mark={}
    for seed in SEEDS:
        for arm in ARMS:
            m=Model(arm).to(dev).eval()
            state=torch.load(ck/f"{arm}_{seed}.pt",map_location=dev,weights_only=True);assert state["epoch"]==8
            m.load_state_dict(state["model"])
            settings=[(arm,"")]+([("r2_"+k,k) for k in INTERVENTIONS] if arm=="r2" else [])
            for name,mode in settings:
                p=pred/f"{stage}_{name}_{seed}.jsonl.gz";mark[p.name]=emit(p,m,mode,docs,packed)
        p=pred/f"{stage}_bm25_{seed}.jsonl.gz";mark[p.name]=emit(p,None,"",docs,packed)
    file=pred/(stage+"_before_labels.json")
    rec={"inputs":hx(sub/"inputs.jsonl"),"checkpoint_sha256":hx(ROOT/"checkpoint_seal.json"),"predictions":mark,"labels_unopened":True}
    if file.exists():assert all(read(file)[k]==v for k,v in rec.items())
    else:save(file,dict(utc=utc(),**rec))
    revealed=True;labs=rows(sub/"labels.jsonl")
    cost={"fit_seconds":seal["fit_seconds"],"peak_gib":max(seal["peak_gib"],torch.cuda.max_memory_allocated(dev)/2**30)}
    summary=report(ROOT,stage,docs,labs,known,cost);save(ROOT/"logs"/(stage+"_result.json"),summary)
    print(utc(),stage,summary["passes"],flush=True)
def main():
    assert sys.flags.isolated and sys.dont_write_bytecode and stage in ("preflight","fit","dev","confirm_a","confirm_b")
    for f in ("logs","predictions","runtime_cache","checkpoints"):(ROOT/f).mkdir(exist_ok=True)
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    assert torch.cuda.is_available();dev=torch.device("cuda");rng(819)
    toy=torch.nn.Linear(2,2).to(dev);opt=torch.optim.AdamW(toy.parameters(),foreach=False)
    toy(torch.ones(1,2,device=dev)).sum().backward();opt.step();del toy,opt
    torch.cuda.reset_peak_memory_stats(dev);sys.addaudithook(audit);locked()
    if stage=="preflight":preflight(dev)
    elif stage=="fit":fit(dev)
    else:evaluate(dev)
    assert not rejected
    save(ROOT/"logs"/(stage+"_access.json"),{"utc":utc(),"opened":sorted(opened),"rejected":rejected})
if __name__=="__main__":main()
