"""Initialize sklearn's system-library resolver before applying the original data guard."""
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"source"))
from sklearn.utils.parallel import _get_threadpool_controller
from worker import fit, Projector

if __name__ == "__main__":
    _get_threadpool_controller()
    p = Projector()
    print("prewarmed runtime",p.status(),flush=True)
    fit(p)
