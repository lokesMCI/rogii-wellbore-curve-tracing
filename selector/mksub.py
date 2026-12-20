"""Final submission: round-1 ranker fitted on a100 candidates of the 336 public wells + (-0.25, +0.75) px shift."""
import os, sys, csv, json
os.environ.update(CK="a100", DEPTH="3", SHIFT="1")
sys.path.insert(0, ".")
from pathlib import Path
import kit, metric, ranker as fin
from joblib import Parallel, delayed
os.chdir(".."); sys.path.insert(0, os.getcwd())
from predict import create_submission
ids = [r["id"] for r in csv.DictReader(open("data/sample_submission.csv"))]
out = Path("test_fin"); out.mkdir(exist_ok=True)
fin._STATE = fin.fit(); fin.CK = "a100t"
def one(k):
    fin.CK = "a100t"
    if (out / f"{k}.json").exists() or not Path(f"tx_a100/{k}.json").exists(): return
    cell = json.dumps(kit.pack(fin.select(k)), separators=(",", ":"), allow_nan=False)
    metric._parse_curves(cell, metric.ParticipantVisibleError, k)
    (out / f"{k}.tmp").write_text(cell); (out / f"{k}.tmp").replace(out / f"{k}.json")
Parallel(n_jobs=int(sys.argv[1]) if len(sys.argv) > 1 else 4)(delayed(one)(k) for k in ids)
done = sum((out / f"{k}.json").exists() for k in ids); print("done", done)
if done == 1000: create_submission(out, ids)
