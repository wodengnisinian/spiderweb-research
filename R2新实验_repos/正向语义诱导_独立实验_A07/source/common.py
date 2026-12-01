import datetime
import gzip
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STAGES = ("bank", "reference", "readout", "dev", "confirm_a", "confirm_b")
SEEDS = (1091, 1289, 1451, 1697, 1879)
CORE = ("bm25", "base", "pool", "maxsim", "uniform")
RESIDUAL = ("pool", "maxsim", "uniform", "raw", "no_style", "r2")
METHODS = ("bm25", "base", *RESIDUAL, "same_flat", "same_donor")
WORDINGS = ("canonical", "alias")

def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def digest_bytes(value):
    return hashlib.sha256(value).hexdigest()

def salted(tag, value):
    return hashlib.sha256((tag + str(value)).encode()).hexdigest()

def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()

def put(path, value):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_name(path.name + ".writing")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")
    os.replace(tmp, path)

def get(path):
    return json.loads(Path(path).read_text(encoding="utf8"))

def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_name(path.name + ".writing")
    with gzip.open(tmp, "wt", encoding="utf8", compresslevel=4) as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(tmp, path)

def rows(path):
    with gzip.open(path, "rt", encoding="utf8") as f:
        return [json.loads(line) for line in f]

def data_path(stage, name):
    return ROOT / "data" / stage / (name + ".jsonl.gz")
