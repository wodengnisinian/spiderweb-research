"""Fetch an immutable author release, retain the original, and package official JSON bytes unchanged."""
from datetime import datetime,timezone
import gzip,hashlib,json,os,subprocess,sys,time,zipfile
from pathlib import Path,PurePosixPath
ROOT=Path(__file__).resolve().parent.parent
URL="https://stanfordnlp.github.io/contract-nli/resources/contract-nli.zip"
def hx(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def main():
    raw=ROOT/"acquisition/raw";raw.mkdir(parents=True,exist_ok=True)
    package=raw/"contract-nli.zip"
    if not package.exists():
        temp=raw/("contract-nli."+str(time.time_ns())+".receiving")
        cmd=["curl.exe" if os.name=="nt" else "curl","-fsSL","--connect-timeout","15","--max-time","220","--retry","2","-o",str(temp),URL]
        res=subprocess.run(cmd,capture_output=True)
        if res.returncode:raise RuntimeError(res.stderr.decode(errors="replace")[-300:])
        assert temp.stat().st_size==65362913
        with zipfile.ZipFile(temp) as z:assert z.testzip() is None
        os.replace(temp,package)
    out=ROOT/"acquisition/official_members";out.mkdir(exist_ok=True)
    receipt={"utc":datetime.now(timezone.utc).isoformat(),"url":URL,"zip_bytes":package.stat().st_size,"zip_sha256":hx(package),"members":{}}
    with zipfile.ZipFile(package) as z:
        for kind in ("train","dev","test"):
            names=[p for p in z.namelist() if PurePosixPath(p).name==kind+".json" and not p.startswith("__MACOSX")]
            assert len(names)==1,(kind,names)
            data=z.read(names[0]);file=out/(kind+".json.gz")
            if not file.exists():
                with file.open("xb") as f:f.write(gzip.compress(data,compresslevel=6,mtime=0))
            assert gzip.decompress(file.read_bytes())==data
            receipt["members"][kind]={"archive_path":names[0],"raw_bytes":len(data),"raw_sha256":hashlib.sha256(data).hexdigest(),
                                      "gzip_bytes":file.stat().st_size,"gzip_sha256":hx(file)}
    with (ROOT/"acquisition/source_register.json").open("x",encoding="utf8") as f:json.dump(receipt,f,indent=2)
    print(json.dumps(receipt),flush=True)
if __name__=="__main__":main()
