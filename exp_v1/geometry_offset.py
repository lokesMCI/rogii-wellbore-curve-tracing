"""geometry-offset: shift traced polylines by a global (dx, dy) and write FLOAT coordinates.
The shift is chosen per fold on the other 4 folds (kit.FOLDS) from GRID by test-mix Curve-PQ.
Selection is unchanged (kit.baseline rule). Note: kit.pack truncates with int(), so use pack()/write() below.
Usage: python geometry_offset.py   (fits out-of-fold, writes pred_geom/, scores, paired vs baseline)"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, "/home/ubuntu/work/kit")
import numpy as np

import kit
import metric

GRID = [(dx, dy) for dy in (0.0, 0.25, 0.5, 0.75, 1.0, 1.25) for dx in (-0.5, -0.25, 0.0)]
CACHE = Path(__file__).parent / "geometry_offset_fit.json"
FALLBACK = (-0.25, 0.75)       # used for wells that are in no fold (the real test set): refit on all 336 wells -> see fit_all()


def shift(curve, dx, dy):
    return [None if p is None else [p[0] + dx, p[1] + dy] for p in curve]


def pack(windows):
    """kit.pack without the int() truncation."""
    slots = []
    for y, predictions in windows:
        predictions = sorted(predictions, key=lambda c: next(p[0] for p in c if p is not None))
        for i, curve in enumerate(predictions):
            if len(slots) <= i:
                slots.append([])
            if slots[i]:
                slots[i].append(None)
            slots[i].extend(None if p is None else [round(float(p[0]), 2), round(float(p[1]) + y, 2)] for p in curve)
    return slots


def write(directory, key, windows):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    cell = json.dumps(pack(windows), separators=(",", ":"), allow_nan=False)
    metric._parse_curves(cell, metric.ParticipantVisibleError, key)
    (directory / f"{key}.json").write_text(cell)


def _well(key):
    row = kit.labels(key)
    gt = metric._parse_curves(row["curves"], ValueError, key)
    zone = metric._parse_zone(row["zone"])
    base = kit.baseline(key)
    out = []
    for dx, dy in GRID:
        cell = json.dumps(pack([(y, [shift(c, dx, dy) for c in curves]) for y, curves in base]))
        out.append(metric.score_well(gt, metric._parse_curves(cell, ValueError, key), zone, chunk=kit.WINDOW))
    return key, out


def fit():
    """Per fold: the GRID shift with the best test-mix Curve-PQ on the wells of the OTHER folds."""
    if CACHE.exists():
        return json.loads(CACHE.read_text())
    with Pool(8) as pool:
        table = dict(pool.imap_unordered(_well, kit.WELLS, chunksize=2))
    choice = {}
    for fold in sorted(set(kit.FOLDS.values())) + ["all"]:
        train = [k for k in kit.WELLS if kit.FOLDS[k] != fold]
        modes = [kit.mode(k) for k in train]
        scores = [kit.mixed([table[k][i] for k in train], modes) for i in range(len(GRID))]
        choice[str(fold)] = GRID[int(np.argmax(scores))]
        print("fold", fold, "->", choice[str(fold)], " ".join(f"{s:.4f}" for s in scores))
    CACHE.write_text(json.dumps(choice))
    return choice


_CHOICE = None


def select(key):
    global _CHOICE
    if _CHOICE is None:
        _CHOICE = fit()
    dx, dy = _CHOICE[str(kit.FOLDS[key])] if key in kit.FOLDS else _CHOICE.get("all", FALLBACK)
    return [(y, [shift(c, dx, dy) for c in curves]) for y, curves in kit.baseline(key)]


if __name__ == "__main__":
    for key in kit.WELLS:
        write("pred_geom", key, select(key))
        if not Path("pred_baseline", f"{key}.json").exists():
            kit.write("pred_baseline", key, kit.baseline(key))
    base = kit.score("pred_baseline")
    new = kit.score("pred_geom")
    kit.paired(new, base)
    for name, f in (("baseline", base), ("geom", new)):   # approx mean F of counted pairs from well means
        print(name, "approx mean F of counted pairs %.4f" % kit.mixed(f["Curve-PQ"] * (f["paired"] + .5 * f["missed"] + .5 * f["spurious"]) / f["paired"].clip(lower=1e-9), f["mode"]))
    base.join(new, lsuffix="_base").to_csv("geom_scores.csv")
