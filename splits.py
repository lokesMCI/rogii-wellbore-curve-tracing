"""Write the fixed well lists: cal.txt (b11 wells never trained on, mode-balanced), val.txt (all cached b12), valfast.txt."""
import csv
import random
from pathlib import Path

import wells
from v2train import is_cal

with open("data/train_manifest.csv") as file:
    part = {r["id"]: r["part"] for r in csv.DictReader(file)}
cached = {p.parent.name for p in Path("cache").glob("*/meta.json")}
rng = random.Random(11)
groups = {}
for key in sorted(k for k in cached if part.get(k) == "b11" and is_cal(k)):
    groups.setdefault(wells.meta(key)["mode"], []).append(key)
cal = []
for mode, keys in groups.items():
    rng.shuffle(keys)
    cal += keys[:100]
Path("cal.txt").write_text("\n".join(sorted(cal)) + "\n")
val = sorted(k for k in cached if part.get(k) == "b12")
Path("val.txt").write_text("\n".join(val) + "\n")
groups = {}
for key in val:
    groups.setdefault(wells.meta(key)["mode"], []).append(key)
fast = []
for mode, count in (("rgb", 20), ("bilevel", 10), ("palette", 10)):
    keys = groups.get(mode, [])
    rng.shuffle(keys)
    fast += keys[:count]
Path("valfast.txt").write_text("\n".join(sorted(fast)) + "\n")
print({m: len(k) for m, k in groups.items()}, "cal", len(cal), "val", len(val), "valfast", len(fast))
print("cal modes", {m: sum(wells.meta(k)["mode"] == m for k in cal) for m in ("rgb", "bilevel", "palette")})
