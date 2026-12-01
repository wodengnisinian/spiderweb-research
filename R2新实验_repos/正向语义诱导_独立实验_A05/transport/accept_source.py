"""Admit the unchanged authors' training file relayed over the authenticated SSH channel."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
stage=ROOT/"transport"/"received_train-v1.1.json"
expected="3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955"
def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        while x:=f.read(262144):
            h.update(x)
    return h.hexdigest()
assert stage.stat().st_size==30288272 and digest(stage)==expected
raw=ROOT/"acquisition/raw"
raw.mkdir(parents=True,exist_ok=True)
canon=raw/"train-v1.1.json"
try:
    os.link(stage,canon)
except FileExistsError:
    assert digest(canon)==expected
now=datetime.now(timezone.utc).isoformat()
receipt=raw/"train-v1.1.json.receipt.json"
if not receipt.exists():
    temp=ROOT/"transport"/"source_receipt_before_publish.json"
    record={"utc":now,"url":"https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json",
            "bytes":30288272,"sha256":expected,"transport":"authors' HTTPS endpoint on desktop, SHA-256 verified on remote"}
    with temp.open("x",encoding="utf8") as f:
        json.dump(record,f,indent=2)
    try:
        os.link(temp,receipt)
    except FileExistsError:
        pass
with receipt.open(encoding="utf8") as f:
    assert json.load(f)["sha256"]==expected
print(now,"verified canonical authors' training file",expected,flush=True)
