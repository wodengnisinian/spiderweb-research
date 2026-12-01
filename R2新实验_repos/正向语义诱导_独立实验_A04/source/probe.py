"""Fresh generic numerical kernel test, independent of all research samples and weights."""
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"]=":4096:8"
import json,sys
from pathlib import Path
import torch
root=Path(__file__).resolve().parent.parent
torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
def check(device):
    ev=torch.nn.Embedding(50,16,padding_idx=0).to(device)
    x=torch.tensor([1,1,0,12,4,5],device=device);v=ev(x);loss=(v @ v.T).square().mean();loss.backward()
    assert torch.isfinite(ev.weight.grad).all()
    if device=="cuda":torch.cuda.synchronize()
out={"torch_version":str(torch.__version__),"cuda_runtime":torch.version.cuda,"python":sys.version,"runtime_only":True}
try:
    if not torch.cuda.is_available():raise RuntimeError("CUDA unavailable")
    check("cuda");out.update(device="cuda",gpu=torch.cuda.get_device_name(0))
except Exception as e:
    check("cpu");out.update(device="cpu",gpu_probe_error=str(e)[:450])
with (root/"device_probe.json").open("x",encoding="utf8") as f:json.dump(out,f,indent=2)
print(json.dumps(out))
