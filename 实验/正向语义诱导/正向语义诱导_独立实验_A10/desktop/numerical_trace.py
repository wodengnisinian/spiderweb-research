"""Retain floating-point intermediates only on the A10 rows with a cross-device rank change."""
from pathlib import Path
from collections import defaultdict
import platform
import sys
import numpy as np
base = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(base / "source"))
from io_core import iterrows, read
from representation import Device, Encoder, features, kernel, percentile, prepare
from fit_loss import score

def main():
    device_name = sys.argv[1]
    assert device_name in ("windows_cpu", "linux_gpu", "linux_cpu")
    hardware = Device(cpu=device_name != "linux_gpu")
    assert hardware.gpu == (device_name == "linux_gpu")
    changed = read(base / "desktop/replay_differences.json")["rankings"]
    required = {(r["seed"], r["article"]) for r in changed}
    wanted = {article for seed, article in required}
    with np.load(base / "weights/shared.npz", allow_pickle=False) as f:
        shared = {k: f[k] for k in f.files}
    encoder = Encoder(next(iterrows(base / "weights/terms.jsonl.gz")), shared["idf"])
    docs = {r["id"]: prepare(r, encoder, shared) for r in iterrows(base / "data/dev/input.jsonl.gz") if r["id"] in wanted}
    out = {}
    for seed in sorted({s for s, _ in required}):
        p = read(base / "weights" / (str(seed)+".json"))
        basis = encoder.query(p["outcome_anchors"])
        with np.load(base / "weights" / (str(seed)+".npz"), allow_pickle=False) as f:
            w = hardware.bind(f["projection"])
        for s, article in sorted(required):
            if seed != s:
                continue
            d = docs[article]
            v = hardware.project(kernel(d["q"], basis), w)
            win = .5 * (np.maximum(0, (d["wx"] @ v.T).T) + d["local"])
            block = .5 * (np.maximum(0, (d["x"] @ v.T).T) + d["lex"])
            matrices = score(features(d, basis, w, hardware), p["params"])
            prefix = f"{seed}_{article}_"
            out[prefix+"wraw"] = win
            out[prefix+"braw"] = block
            out[prefix+"wranks"] = percentile(win)
            out[prefix+"branks"] = percentile(block)
            for r in changed:
                if r["seed"] == seed and r["article"] == article:
                    out[prefix+r["method"]+str(r["query"])] = matrices[r["method"]][r["query"]]
    output = base / "desktop" / ("trace_"+device_name+".npz")
    with output.open("xb") as f:
        np.savez_compressed(f, **out)
    print(platform.platform(), device_name, len(out), output.stat().st_size)
if __name__ == "__main__":
    main()
