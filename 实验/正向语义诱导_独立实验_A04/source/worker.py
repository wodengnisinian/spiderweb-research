"""Numerical worker for the isolated A04 stage; one atomic resumable checkpoint per fitted arm/seed."""
import os
from pathlib import Path
SRC=Path(__file__).resolve().parent;ROOT=SRC.parent
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):os.environ[key]="1"
for key,dirname in (("TORCH_HOME","torch"),("XDG_CACHE_HOME","xdg"),("TRITON_CACHE_DIR","triton"),("TORCHINDUCTOR_CACHE_DIR","inductor"),("CUDA_CACHE_PATH","cuda")):
    os.environ[key]=str(ROOT/"runtime_cache"/dirname)
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8";os.environ["PYTHONDONTWRITEBYTECODE"]="1"
import datetime,gzip,hashlib,json,sys,time
sys.path.insert(0,str(SRC))
import numpy as np
import torch
from encoding import vocabulary,pack
from model import ARMS,SEEDS,METHODS,Ranker,objective,checks
from stats import summarize
stage=sys.argv[1];open_labels=False;seen=set();blocked=[]
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def hx(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        while b:=f.read(262144):h.update(b)
    return h.hexdigest()
def read(path):
    with path.open(encoding="utf8") as f:return json.load(f)
def js(path,value):
    with path.open("x",encoding="utf8") as f:json.dump(value,f,ensure_ascii=False,allow_nan=False,indent=2)
def rows(path):
    with path.open(encoding="utf8") as f:return [json.loads(l) for l in f]
def verify_source():
    expected=read(ROOT/"preanalysis_commitment.json")["files"]
    for rel,checksum in expected.items():assert hx(ROOT/rel)==checksum,rel
    return expected
def guard(event,args):
    if event in ("socket.connect","socket.bind","subprocess.Popen","os.system","os.posix_spawn"):
        blocked.append(event);raise PermissionError(event)
    if event!="open" or not isinstance(args[0],(str,bytes,os.PathLike)):return
    p=Path(os.fsdecode(args[0])).resolve()
    if ROOT in p.parents:
        rel=p.relative_to(ROOT).as_posix()
        if rel.startswith("acquisition/") or (rel.startswith("data/") and rel.split("/")[1]!=stage) or (rel.startswith("data/") and rel.endswith("/labels.jsonl") and stage!="fit" and not open_labels):
            blocked.append(rel);raise PermissionError(rel)
        seen.add(rel);return
    libs=(Path(sys.base_prefix).resolve(),Path(sys.prefix).resolve(),Path("/usr/lib"),Path("/usr/local/cuda"),Path("/proc"),Path("/sys"),Path("/dev"),Path("/usr/share/zoneinfo"))
    if p.as_posix() not in ("/etc/ld.so.cache","/etc/localtime") and not any(p==v or v in p.parents for v in libs):
        blocked.append(str(p));raise PermissionError("outside the new experiment: "+str(p))
def seed_it(s):
    torch.manual_seed(s)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(s)
def weights_digest(net):
    digest=hashlib.sha256()
    for k,v in net.state_dict().items():digest.update(k.encode());digest.update(v.detach().cpu().numpy().tobytes())
    return digest.hexdigest()
def fit(device):
    ck=ROOT/"checkpoints";log=ROOT/"logs";fitdir=ROOT/"data/fit"
    assert not (ROOT/"data/dev").exists() and not (ROOT/"checkpoint_seal.json").exists()
    docs=rows(fitdir/"inputs.jsonl");labels=rows(fitdir/"labels.jsonl")
    assert [d["id"] for d in docs]==[y["id"] for y in labels] and len(docs)>=35 and sum(len(y["gold"]) for y in labels)>=250
    vfile=ck/"vocabulary.json.gz"
    if vfile.exists():
        with gzip.open(vfile,"rt",encoding="utf8") as f:lang=json.load(f)
    else:
        lang=vocabulary(docs)
        with gzip.open(vfile,"xt",encoding="utf8") as f:json.dump(lang,f,ensure_ascii=False,separators=(",",":"))
    cache={}
    packed=[pack(d,lang,device,cache) for d in docs]
    gold=[torch.tensor(y["gold"],dtype=torch.long,device=device) for y in labels]
    lock=hx(ROOT/"preanalysis_commitment.json")
    start=time.monotonic()
    for seed in SEEDS:
        for arm in ARMS:
            file=ck/(arm+"_"+str(seed)+".pt");logdir=log/(arm+"_"+str(seed));logdir.mkdir(exist_ok=True)
            seed_it(seed);model=Ranker(len(lang["vocab"]),arm).to(device)
            init=weights_digest(model);opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01,foreach=False)
            first=0;losses=[]
            if file.exists():
                saved=torch.load(file,map_location=device,weights_only=True)
                assert saved["seed"]==seed and saved["arm"]==arm and saved["lock"]==lock and saved["initial"]==init
                model.load_state_dict(saved["model"]);opt.load_state_dict(saved["optimizer"])
                first=saved["epoch"];losses=saved["losses"]
                # A host interruption may fall between atomic checkpoint replace and its small receipt.
                missing=logdir/(f"epoch_{first:02d}.json")
                if not missing.exists():js(missing,{"epoch":first,"utc":utc(),"loss":losses[-1],"checkpoint_hash":hx(file),"recovered_receipt":True})
                del saved
            model.train()
            for ep in range(first,8):
                perm=np.random.default_rng(seed*1009+ep).permutation(len(docs));acc=[]
                for j in range(0,len(perm),4):
                    ids=perm[j:j+4];opt.zero_grad(set_to_none=True);loss_sum=0
                    for idx in ids:
                        logits=model(packed[idx]);loss=objective(logits,gold[idx]);(loss/len(ids)).backward()
                        loss_sum+=loss.detach()
                    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
                    opt.step();acc.append(float((loss_sum/len(ids)).cpu()))
                losses.append(float(np.mean(acc)));assert np.isfinite(losses[-1])
                temp=file.with_suffix(".saving")
                torch.save({"seed":seed,"arm":arm,"epoch":ep+1,"initial":init,"lock":lock,"model":model.state_dict(),"optimizer":opt.state_dict(),"losses":losses},temp)
                os.replace(temp,file)
                js(logdir/(f"epoch_{ep+1:02d}.json"),{"epoch":ep+1,"utc":utc(),"loss":losses[-1],"checkpoint_hash":hx(file)})
            # Standard entry-point reload check after the final checkpoint.
            probe=packed[0];model.eval()
            with torch.no_grad():before=model(probe)
            loaded=torch.load(file,map_location=device,weights_only=True);assert loaded["epoch"]==8
            model.load_state_dict(loaded["model"])
            with torch.no_grad():after=model(probe)
            assert torch.equal(before,after)
            report=logdir/"finished.json"
            if not report.exists():js(report,{"seed":seed,"arm":arm,"parameters":sum(v.numel() for v in model.parameters()),"initial_hash":init,"reload_equal":True,"utc":utc()})
            del model,opt,loaded
            print(utc(),"checkpoint",seed,arm,"elapsed",round(time.monotonic()-start,1),flush=True)
    code=verify_source()
    js(ROOT/"checkpoint_seal.json",{"utc":utc(),"code":code,"seeds":SEEDS,"device":str(device),"torch":str(torch.__version__),"numpy":np.__version__,
       "files":{p.name:hx(p) for p in ck.iterdir() if p.is_file()},"training_files":{p.name:hx(p) for p in fitdir.glob("*.jsonl")},
       "documents":len(docs),"queries":sum(len(a["gold"]) for a in labels),"from_random_initialization":True})
def ranks_to(path,docs,packed,model,mode):
    with gzip.open(path,"xt",encoding="utf8") as out,torch.no_grad():
        for doc,x in zip(docs,packed):
            if mode=="bm25":z=x["bm"].scatter(1,x["source"][:,None],-1e4)
            else:z=model(x,mode)
            ss=z.detach().cpu().numpy();assert np.isfinite(ss).all()
            order=np.argsort(-ss,axis=1,kind="stable")
            ranked=[[int(v) for v in row if v!=source] for row,source in zip(order,doc["source_mask"])]
            out.write(json.dumps({"id":doc["id"],"rank":ranked},separators=(",",":"))+"\n")
def assess(device):
    global open_labels
    seal=read(ROOT/"checkpoint_seal.json");assert verify_source()==seal["code"]
    ck=ROOT/"checkpoints"
    for rel,digest in seal["files"].items():assert hx(ck/rel)==digest
    with gzip.open(ck/"vocabulary.json.gz","rt",encoding="utf8") as f:lang=json.load(f)
    folder=ROOT/"data"/stage;inputs=folder/"inputs.jsonl";docs=rows(inputs)
    if not docs:
        js(ROOT/"logs"/(stage+"_result.json"),{"split":stage,"documents":0,"queries":0,"titles":0,"enough":False,"passes":False,"arms":{},"paired":{}})
        return
    cache={};packed=[pack(d,lang,device,cache) for d in docs]; pred=ROOT/"predictions";individual={}
    for seed in SEEDS:
        for arm in ARMS:
            model=Ranker(len(lang["vocab"]),arm).to(device);model.eval()
            state=torch.load(ck/(arm+"_"+str(seed)+".pt"),map_location=device,weights_only=True)
            model.load_state_dict(state["model"]);del state
            modes=[(arm,"")]
            if arm=="r2":modes.extend([("r2_no_pair","no_pair"),("r2_swap_dense","swap_dense")])
            for name,mode in modes:
                file=pred/(stage+"_"+name+"_"+str(seed)+".jsonl.gz");ranks_to(file,docs,packed,model,mode);individual[file.name]=hx(file)
            del model
        file=pred/(stage+"_bm25_"+str(seed)+".jsonl.gz");ranks_to(file,docs,packed,None,"bm25");individual[file.name]=hx(file)
    js(pred/(stage+"_before_labels.json"),{"utc":utc(),"rank_hashes":individual,"inputs_hash":hx(inputs),"checkpoint_seal":hx(ROOT/"checkpoint_seal.json"),"labels_unopened":True})
    open_labels=True;yy=rows(folder/"labels.jsonl")
    rr=summarize(ROOT,stage,docs,yy);js(ROOT/"logs"/(stage+"_result.json"),rr)
    print(utc(),stage,"preregistered gate",rr["passes"],flush=True)
def main():
    assert stage in ("fit","dev","confirm_a","confirm_b") and sys.flags.isolated and sys.dont_write_bytecode
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    device=torch.device(read(ROOT/"device_probe.json")["device"])
    # Initialize numeric libraries and optimizer on unrelated numeric scratch input; no study data loaded.
    seed_it(61113);warm=torch.nn.Linear(2,2).to(device);opt=torch.optim.AdamW(warm.parameters(),foreach=False);warm(torch.ones(1,2,device=device)).sum().backward();opt.step();del opt,warm
    sys.addaudithook(guard);verify_source()
    t=time.monotonic()
    if stage=="fit":
        path=ROOT/"logs/math_checks.json"
        if not path.exists():js(path,checks())
        fit(device)
    else:assess(device)
    assert not blocked
    js(ROOT/"logs"/(stage+"_access.json"),{"utc":utc(),"device":str(device),"seconds":time.monotonic()-t,"paths":sorted(seen),"blocked":blocked})
if __name__=="__main__":main()
