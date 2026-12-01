"""Characterize cross-device order changes using the frozen A10 parameters."""
import json
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

base = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(base / "source"))
from io_core import SEEDS, iterrows, now, read
from representation import Device, Encoder, features, prepare
from fit_loss import score

def selected_ap(order, gold):
    pos = sorted(i for i, node in enumerate(order, 1) if node in gold)
    return sum(i / k for i, k in enumerate(pos, 1)) / len(pos)

def pair_credit(first, second, g, h):
    ga, gb = g - h, h - g
    if not ga or not gb:
        return None
    margin = selected_ap(first, ga) + selected_ap(second, gb) - selected_ap(first, gb) - selected_ap(second, ga)
    return .5 if abs(margin) < 1e-12 else float(margin > 0)

def main():
    phase = "dev"
    rt = Device(cpu=True)
    with np.load(base / "weights/shared.npz", allow_pickle=False) as f:
        shared = {k: f[k] for k in f.files}
    enc = Encoder(next(iterrows(base / "weights/terms.jsonl.gz")), shared["idf"])
    docs = [prepare(d, enc, shared) for d in iterrows(base / "data" / phase / "input.jsonl.gz")]
    truth = list(iterrows(base / "data" / phase / "labels.jsonl.gz"))
    rows = []
    credit_changes = []
    for seed in SEEDS:
        cfg = read(base / "weights" / (str(seed) + ".json"))
        anchor = enc.query(cfg["outcome_anchors"])
        with np.load(base / "weights" / (str(seed) + ".npz"), allow_pickle=False) as f:
            w = f["projection"]
        archive = iterrows(base / "predictions" / phase / (str(seed) + ".jsonl.gz"))
        for batch, jud, ref in zip(docs, truth, archive, strict=True):
            assert jud["id"] == ref["id"]
            scores = score(features(batch, anchor, w, rt), cfg["params"])
            for method, block in scores.items():
                cpu = np.argsort(-block.round(6), axis=1, kind="stable")
                remote = np.asarray(ref["order"][method])
                changed = set(np.flatnonzero((cpu != remote).any(axis=1)).tolist())
                for q in sorted(changed):
                    raw = block[q]
                    ix = np.flatnonzero(cpu[q] != remote[q])
                    positions = np.argsort(remote[q])
                    inversions = []
                    for k, a in enumerate(ix):
                        for b in ix[k+1:]:
                            n1, n2 = cpu[q, a], cpu[q, b]
                            if positions[n1] > positions[n2]:
                                inversions.append({"cpu_score_gap": float(raw[n1] - raw[n2]),
                                                   "cpu_rounded_tie": bool(raw[n1].round(6) == raw[n2].round(6))})
                    gold = set(jud["gold"][q])
                    rows.append({"seed": seed, "article": ref["id"], "query": q, "method": method,
                                 "first_changed_rank": int(ix.min()+1), "max_rank_displacement": int(max(abs(positions[cpu[q,i]]-i) for i in ix)),
                                 "inversions": inversions,
                                 "delta_ap": selected_ap(cpu[q], gold) - selected_ap(remote[q], gold)})
                if not changed:
                    continue
                for i, j, _ in jud["pairs"]:
                    if i not in changed and j not in changed:
                        continue
                    g, h = set(jud["gold"][i]), set(jud["gold"][j])
                    a = pair_credit(cpu[i], cpu[j], g, h)
                    b = pair_credit(remote[i], remote[j], g, h)
                    if a != b:
                        credit_changes.append([seed, ref["id"], i, j, method, a, b])
    audit = read(base / "desktop_verification.json")["cpu_checkpoint_replay"]["dev"]
    assert len(rows) == audit["rankings"] - audit["full_order_identical"]
    summary = {"utc": now(), "changed_rankings": len(rows),
               "first_rank_affected": min((r["first_changed_rank"] for r in rows), default=None),
               "max_rank_displacement": max((r["max_rank_displacement"] for r in rows), default=0),
               "inverted_pairs": sum(len(r["inversions"]) for r in rows),
               "max_absolute_cpu_score_gap": max((abs(i["cpu_score_gap"]) for r in rows for i in r["inversions"]),default=0),
               "queries_with_ap_change": sum(r["delta_ap"] != 0 for r in rows),
               "switch_credit_changes": credit_changes,
               "rankings": rows}
    with (base / "desktop/replay_differences.json").open("x", encoding="utf8") as f:
        json.dump(summary,f,indent=2)
    print({k:v for k,v in summary.items() if k != "rankings"})
if __name__ == "__main__":
    main()
