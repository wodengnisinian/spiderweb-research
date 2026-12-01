"""Resolve path-format alerts against the recorded A01 numerical runtime registration."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path,PurePosixPath
D=Path(__file__).resolve().parent
BASE=D.parent
def read(p):
    with p.open(encoding="utf8") as f:return json.load(f)
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def main():
    file=D/"六轮输入隔离核验.json";raw=read(file)
    r=BASE/"正向语义诱导_独立实验_A01";a=read(r/"input_access_audit.json");reg=read(r/"registration.json")
    library=PurePosixPath(a["runtime_library"])
    dist=library.parent/(library.name+"-"+reg["numpy"]+".dist-info")
    assert library.as_posix() in reg["permitted_library_roots"] and library.parent.as_posix() in reg["permitted_library_roots"]
    found=[]
    for n,receipt,item in raw["unexpected_research_paths_in_model_access_logs"]:
        assert n=="A01" and receipt=="input_access_audit.json" and item in a["all_opened_files_before_manifest"]
        assert item.startswith("runtime/");p=PurePosixPath(item.removeprefix("runtime/"))
        assert (library in p.parents and p.suffix in (".py",".pyc")) or p==dist/"direct_url.json"
        found.append({"entry":item,"classification":"registered A01 NumPy source/bytecode" if library in p.parents else "registered NumPy package installation metadata"})
    assert not a["external_research_files"]
    output={"utc":datetime.now(timezone.utc).isoformat(),"first_pass_audit_sha256":sha(file),"original_A01_audit_sha256":sha(r/"input_access_audit.json"),
            "A01_registration_sha256":sha(r/"registration.json"),"numpy":reg["numpy"],"verified_generic_runtime_entries":len(found),
            "unresolved_paths":0,"entries":found}
    with (D/"运行库条目复核.json").open("x",encoding="utf8") as f:json.dump(output,f,ensure_ascii=False,indent=2)
    print(len(found),"registered NumPy entries; 0 unresolved")
if __name__=="__main__":main()
