"""Submission from any selector module (imports production = fin.py) on the a100 test candidates."""
import os, sys, csv, json, importlib
os.environ.update(CK="a100", DEPTH="3", SHIFT="1")
sys.path.insert(0, ".")
from pathlib import Path
import kit, metric, production
name, outname = sys.argv[1], sys.argv[2]
mod = importlib.import_module(name)
from joblib import Parallel, delayed
os.chdir(".."); sys.path.insert(0, os.getcwd())
from predict import create_submission
ids = [r["id"] for r in csv.DictReader(open("data/sample_submission.csv"))]
out = Path(outname); out.mkdir(exist_ok=True)
if production._STATE is None: production._STATE = production.fit()
def one(k):
    production.CK = "a100t"
    if hasattr(mod, "CK"): mod.CK = "a100t"
    if (out / f"{k}.json").exists(): return
    cell = json.dumps(kit.pack(mod.select(k)), separators=(",", ":"), allow_nan=False)
    metric._parse_curves(cell, metric.ParticipantVisibleError, k)
    (out / f"{k}.tmp").write_text(cell); (out / f"{k}.tmp").replace(out / f"{k}.json")
Parallel(n_jobs=int(sys.argv[3]) if len(sys.argv) > 3 else 4)(delayed(one)(k) for k in ids)
done = sum((out / f"{k}.json").exists() for k in ids); print("done", done)
if done == 1000: create_submission(out, ids)
