"""Measure the frozen readout and competitors on A04 fit data only."""
import datetime
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "source"))
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import numpy as np
import torch
from model import Ranker, SEEDS
from encoding import pack

def load(path):
    with path.open(encoding="utf8") as f:
        return json.load(f)

def rows(name):
    with (ROOT / "data" / "fit" / name).open(encoding="utf8") as f:
        return [json.loads(line) for line in f]

def restrict(event, args):
    if event.startswith("socket.") or event in ("os.system", "subprocess.Popen"):
        raise PermissionError(event)
    if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
        p = Path(os.fsdecode(args[0])).resolve()
        if "spiderweb_" in p.as_posix() and ROOT not in p.parents:
            raise PermissionError("outside A04")
        if ROOT in p.parents:
            rel = p.relative_to(ROOT).parts
            if rel[0] in ("acquisition", "predictions", "logs") or (rel[0] == "data" and rel[1] != "fit"):
                raise PermissionError("outside the fit-only diagnostic")
            if rel[0] not in ("data", "checkpoints", "source", "fit_diagnostics", "checkpoint_seal.json", "device_probe.json"):
                raise PermissionError("not needed for fit-only diagnosis")

def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    device = torch.device(load(ROOT / "device_probe.json")["device"])
    torch.ones(1, device=device).sum().item()
    sys.addaudithook(restrict)
    docs = rows("inputs.jsonl")
    labels = rows("labels.jsonl")
    seal = load(ROOT / "checkpoint_seal.json")
    with gzip.open(ROOT / "checkpoints/vocabulary.json.gz", "rt", encoding="utf8") as f:
        vocab = json.load(f)
    cache = {}
    batch = [pack(d, vocab, device, cache) for d in docs]
    per_seed = {}
    with torch.no_grad():
        for seed in SEEDS:
            name = f"r2_{seed}.pt"
            with (ROOT / "checkpoints" / name).open("rb") as f:
                assert hashlib.sha256(f.read()).hexdigest() == seal["files"][name]
            model = Ranker(len(vocab["vocab"]), "r2").to(device)
            state = torch.load(ROOT / "checkpoints" / name, map_location=device, weights_only=True)
            model.load_state_dict(state["model"])
            model.eval()
            s = torch.nn.functional.softplus(model.scales) + .0001
            stats = []
            corr = []
            for b, label in zip(batch, labels, strict=True):
                full = model(b)
                unary_mix = model(b, "no_pair")
                swap = model(b, "swap_dense")
                lexical = b["bm"].scatter(1, b["source"][:, None], -1.e4)
                sy = torch.as_tensor(label["gold"], device=device)
                base_hit = unary_mix.argmax(dim=1) == sy
                full_hit = full.argmax(dim=1) == sy
                metrics = [full_hit, base_hit, swap.argmax(dim=1) == sy, lexical.argmax(dim=1) == sy,
                           base_hit & ~full_hit, full_hit & ~base_hit]
                stats.append([x.float().mean().item() for x in metrics])
                eligible = torch.arange(full.shape[1], device=device)[None, :] != b["source"][:, None]
                pair = (full - unary_mix)[eligible].reshape(len(sy), -1)
                u = (unary_mix - s[2] * b["bm"])[eligible].reshape(len(sy), -1)
                a = pair - pair.mean(1, keepdim=True)
                c = u - u.mean(1, keepdim=True)
                corr.extend((torch.sum(a*c, dim=1) / (a.norm(dim=1)*c.norm(dim=1)).clamp_min(1.e-8)).cpu().tolist())
            keys = ("r2_top1", "without_pair_top1", "rotated_dense_top1", "bm25_top1",
                    "adding_pair_breaks_correct_top1", "adding_pair_fixes_top1")
            per_seed[str(seed)] = dict(zip(keys, np.mean(stats, axis=0).tolist()))
            per_seed[str(seed)]["pair_unary_within_question_pearson_median"] = float(np.median(corr))
    summary = {k: float(np.mean([r[k] for r in per_seed.values()])) for k in next(iter(per_seed.values()))}
    record = {"phase": "posthoc_fit_only", "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "documents": len(docs), "queries": sum(len(d["queries"]) for d in docs),
              "weights": "frozen A04 only", "per_seed": per_seed, "summary": summary}
    with (ROOT / "fit_diagnostics" / "fit_only.json").open("x", encoding="utf8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary), flush=True)

if __name__ == "__main__":
    main()
