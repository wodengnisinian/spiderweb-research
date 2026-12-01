"""Observe research workers and integrity after the last A10 process exits."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess

root = Path(__file__).resolve().parents[1]
assert root.name.startswith("spiderweb_prospective_20261201_A10_")
proc = Path("/proc")
ancestors = set()
pid = os.getpid()
while pid and pid not in ancestors:
    ancestors.add(pid)
    proc_status = (proc / str(pid) / "status").read_text()
    pid = int(next(s.split()[1] for s in proc_status.splitlines() if s.startswith("PPid:")))

def integrity(name, expected):
    with (root / name).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == expected

files = json.loads((root / "manifest.json").read_text())["files"]
match = sum(integrity(n,h) for n,h in files.items())
workers = []
for record in proc.iterdir():
    if not record.name.isdigit() or int(record.name) in ancestors:
        continue
    try:
        cwd = str((record / "cwd").resolve(strict=True))
        command = (record / "cmdline").read_bytes()
        if "spiderweb_prospective_20261201_" in cwd or b"/tmp/spiderweb_prospective_20261201_" in command:
            workers.append({"pid": int(record.name), "program": (record / "comm").read_text().strip()})
    except (OSError, ProcessLookupError):
        continue
exit_codes = {p.stem: int(p.read_text().strip()) for p in root.glob("*.exit")}
pending = sorted(str(p.relative_to(root)) for p in root.rglob("*") if ".partial" in p.name or ".transfer." in p.name)
confirm_paths = sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.name.startswith("confirm"))
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                     text=True, capture_output=True, check=True).stdout.strip()
compute = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                         text=True, capture_output=True, check=True).stdout.strip()
result = {
    "utc": datetime.now(timezone.utc).isoformat(), "registered_files": len(files), "sha256_verified": match,
    "exit_codes": exit_codes, "research_workers_excluding_this_read_only_check": workers,
    "server_confirmation_files": confirm_paths, "pending_transfers_or_runs": pending,
    "A11_run_directory_present": any(root.parent.glob("spiderweb_prospective_20261201_A11_*")),
    "gpu_name_used_MiB_utilization_percent": gpu, "gpu_compute_processes_reported": len(compute.splitlines()) if compute else 0
}
assert match == len(files) and not workers and not pending and not confirm_paths
assert exit_codes["registered_run"] == exit_codes["postrank_gpu_trace"] == exit_codes["postrank_cpu_trace"] == 0
with (root / "desktop/closeout_server.json").open("x", encoding="utf8") as f:
    json.dump(result, f, indent=2)
print(json.dumps(result))
