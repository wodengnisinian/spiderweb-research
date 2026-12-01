"""Unrelated scratch fixture for A04 end-to-end training plumbing, never used as research observations."""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8";os.environ["OMP_NUM_THREADS"]="1"
import io,json,sys
from pathlib import Path
SRC=Path(__file__).resolve().parent;ROOT=SRC.parent;sys.path.insert(0,str(SRC))
import torch
from encoding import vocabulary,pack
from model import ARMS,Ranker,checks,objective
torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.manual_seed(14381)
dev=torch.device(json.loads((ROOT/"device_probe.json").read_text(encoding="utf8"))["device"])
subjects="apricot bassoon compass dahlia elm flute gravel hazel iris juniper".split()
doc={"id":"scratch-only","nodes":[[s+" register","inventory lists "+s+" in a workshop entry beside a longer description and shows quantities for neighboring categories"] for s in subjects],
     "queries":["when the inventory compares objects recorded with "+s+" which explanatory passage provides supporting material from another shelf" for s in subjects[:4]],
     "source_mask":[0,1,2,3]}
v=vocabulary([doc]);p=pack(doc,v,dev,{});gold=torch.tensor([4,5,6,7],device=dev)
res={}
for arm in ARMS:
    torch.manual_seed(1011);m=Ranker(len(v["vocab"]),arm).to(dev);opt=torch.optim.AdamW(m.parameters(),lr=.002,foreach=False)
    init=m(p);assert init.shape==(4,10) and torch.all(init[torch.arange(4,device=dev),p["source"]]==-1e4)
    opt.zero_grad();l=objective(init,gold);l.backward();assert all(torch.isfinite(x.grad).all() for x in m.parameters() if x.grad is not None)
    opt.step();updated=m(p);assert not torch.allclose(init,updated)
    buf=io.BytesIO();torch.save(m.state_dict(),buf);buf.seek(0);m.load_state_dict(torch.load(buf,weights_only=True,map_location=dev));assert torch.equal(updated,m(p))
    res[arm]={"params":sum(v.numel() for v in m.parameters()),"finite_gradients":True,"reload_exact":True}
assert len({v["params"] for v in res.values()})==1
out={"synthetic_plumbing_only":True,"device":str(dev),"models":res,"math":checks()}
with (ROOT/"preflight_receipt.json").open("x",encoding="utf8") as f:json.dump(out,f,indent=2)
print(json.dumps(out),flush=True)
