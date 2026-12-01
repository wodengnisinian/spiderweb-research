from pathlib import Path
from datetime import datetime,timezone
import json
root=Path(__file__).resolve().parent.parent
paths=[*sorted((root/"transport").glob("*.transfer")), *sorted((root/"transport").glob("received_*.json"))]
print(datetime.now(timezone.utc).isoformat(), json.dumps([[p.name,p.stat().st_size] for p in paths]),flush=True)
