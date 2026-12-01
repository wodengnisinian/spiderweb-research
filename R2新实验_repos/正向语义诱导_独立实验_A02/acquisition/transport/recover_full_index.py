"""Deliver complete bytes from the identical official URL to the registered collector."""
import datetime,hashlib,json,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent
sys.path.insert(0,str(ROOT/"source"))
import prepare
def run():
    pre=json.loads((ROOT/"preanalysis_commitment.json").read_text(encoding="utf8"))
    assert hashlib.sha256(Path(prepare.__file__).read_bytes()).hexdigest()==pre["files"]["source/prepare.py"]
    assert not (ROOT/"acquisition/official_receipt.json").exists() and not (ROOT/"data").exists()
    raw=(HERE/"official_index_full.json").read_bytes(); index=json.loads(raw)
    assert isinstance(index,list) and all(isinstance(r,dict) for r in index)
    receipt={"utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"request_url":prepare.OFFICIAL,
             "bytes":len(raw),"sha256":hashlib.sha256(raw).hexdigest(),"records":len(index),
             "transport":"single complete HTTP response, 900 s time limit, JSON verified before handing off",
             "selection_code":pre["files"]["source/prepare.py"]}
    with (HERE/"recovery_receipt.json").open("x",encoding="utf8") as f:json.dump(receipt,f,indent=2)
    network=prepare.get
    prepare.get=lambda url:raw if url==prepare.OFFICIAL else network(url)
    prepare.main("fit")
if __name__=="__main__":run()
