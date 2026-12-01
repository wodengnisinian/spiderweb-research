"""Alternate network path to exactly the sources in the locked A02 collector."""
import datetime
import gzip
import hashlib
import json
import re
import shlex
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent
sys.path.insert(0,str(ROOT/"source"))
import prepare
def collect(group,execute,remote_transport):
    assert group in ("fit","confirm_1","confirm_2")
    pre=json.loads((ROOT/"preanalysis_commitment.json").read_text(encoding="utf8"))
    assert hashlib.sha256(Path(prepare.__file__).read_bytes()).hexdigest()==pre["files"]["source/prepare.py"]
    receipt=json.loads((HERE/"server_official_index_full.receipt.json").read_text(encoding="utf8"))
    raw=(HERE/"server_official_index_full.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest()==receipt["sha256"] and len(json.loads(raw))==receipt["records"]
    assert re.fullmatch(r"/tmp/spiderweb_prospective_[0-9A-Za-z_]+",remote_transport)
    cache=remote_transport+"/rfc_transport_cache"
    execute("mkdir -p "+cache)
    def fetch(url):
        if url==prepare.OFFICIAL:return raw
        uri=re.fullmatch(r"https://www[.]rfc-editor[.]org/rfc/rfc([0-9]+)[.]txt",url)
        if not uri:raise ValueError("Undeclared source")
        file=cache+"/"+uri[1]+".txt"
        script=("set -e; if test ! -s "+file+"; then curl -fsSL --compressed --retry 2 --connect-timeout 10 --max-time 60 "
                +shlex.quote(url)+" -o "+file+".receiving; mv -n "+file+".receiving "+file+"; fi; gzip -c "+file)
        try:return gzip.decompress(execute(script))
        except (RuntimeError,OSError) as error:raise OSError(str(error)[-250:]) from error
    note={"utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),"urls":"exact URLs from registered source/prepare.py",
          "index_sha256":receipt["sha256"],"index_bytes":receipt["bytes"],"index_records":receipt["records"],
          "selection_source_sha256":pre["files"]["source/prepare.py"],"alternate_network":"authorized compute server HTTPS; gzip over SSH",
          "transport_script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),"group":group}
    with (HERE/(group+"_transport.json")).open("x",encoding="utf8") as f:json.dump(note,f,indent=2)
    prepare.get=fetch
    prepare.main(group)
