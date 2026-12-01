"""Compare registered input and fitted-state digests without opening research data."""
from datetime import datetime, timezone
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

control = Path(__file__).resolve().parent
root = control.parent
rounds = {}
groups = {}
for number in range(1, 11):
    label = f"A{number:02d}"
    manifest = root / ("正向语义诱导_独立实验_" + label) / "manifest.json"
    original = manifest.read_bytes()
    files = json.loads(original)["files"]
    categories = {"visible_inputs": {}, "evaluation_or_training_labels": {}, "fitted_state_and_vocabulary": {}}
    for name, fingerprint in files.items():
        leaf = name.rsplit("/", 1)[-1]
        stem = leaf.split(".", 1)[0]
        if name.startswith(("data/", "samples/")):
            if stem in {"input", "inputs", "visible", "text"}:
                categories["visible_inputs"][name] = fingerprint
            elif stem in {"gold", "labels"}:
                categories["evaluation_or_training_labels"][name] = fingerprint
        elif name.startswith(("checkpoints/", "weights/")) and leaf not in {"seal.json", "freeze.json"}:
            categories["fitted_state_and_vocabulary"][name] = fingerprint
    assert all(categories.values()), label
    groups[label] = {v for category in categories.values() for v in category.values()}
    rounds[label] = {"manifest_sha256": sha256(original).hexdigest(), "manifest_files": len(files), "selected": categories}
pairs = {a + "|" + b: sorted(groups[a] & groups[b]) for a, b in combinations(rounds, 2)}
receipt = {
    "utc": datetime.now(timezone.utc).isoformat(),
    "rounds": rounds,
    "number_of_manifest_entries": sum(row["manifest_files"] for row in rounds.values()),
    "number_of_selected_entries": sum(len(part) for r in rounds.values() for part in r["selected"].values()),
    "pairs": pairs,
    "scope": "Compare recorded whole-file hashes across rounds for model-visible examples, reference labels, vocabularies and serialized fitted parameters. This check neither reads older research samples nor measures partial overlap or common phrases across different corpora."
}
with (control / "十轮输入与权重清单对照.json").open("x", encoding="utf8") as f:
    json.dump(receipt, f, ensure_ascii=False, indent=2)
print("file entries", receipt["number_of_manifest_entries"], "selected", receipt["number_of_selected_entries"], "pairs", len(pairs), "digest matches", sum(map(len, pairs.values())))
