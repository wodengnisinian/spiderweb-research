"""Report byte counts and receipt existence without opening any research sample."""
from pathlib import Path
from datetime import datetime,timezone
import json
root=Path(__file__).resolve().parent.parent
raw=root/"acquisition"/"raw"
print(json.dumps({"utc":datetime.now(timezone.utc).isoformat(),"files":[[p.name,p.stat().st_size] for p in raw.glob("*") if p.is_file()]},ensure_ascii=False),flush=True)
