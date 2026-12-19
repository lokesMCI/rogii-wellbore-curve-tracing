"""Offline selection on dumped candidates (v2predict --dump).

table : per-candidate table of a set of wells (exists, quality, best F against the annotation, oracle flag)
fit   : isotonic calibration of exists*quality -> P(candidate is the best match of an annotated curve), on CAL only
sweep : Curve-PQ of a set of wells over thresholds, with the calibration and with the oracle selection
write : final <id>.json files at one threshold
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.isotonic import IsotonicRegression

import evaluate
import wells
from data import metric
from predict import validate_cell
from prepare import labels
from v2predict import WINDOW, choose, length


def arrays(curve):
    parts, part = [], []
    for p in curve + [None]:
        if p is None:
            if len(part) >= 2:
                parts.append(np.array(part, float))
            part = []
        else:
            part.append(p)
    return parts


def well_table(job):
    """Rows (exists, quality, length, F of the Hungarian match or 0, best F against any annotated curve)."""
    directory, key = job
    row = labels(key)
    zone = metric._parse_zone(row["zone"])
    truth = metric._Parts(metric._parse_curves(row["curves"], ValueError, key))
    rows = []
    for y, cands in json.loads((Path(directory) / f"{key}.cand.json").read_text()):
        zc = zone.copy()
        zc[:, 1] = np.maximum(zc[:, 1], y)
        zc[:, 3] = np.minimum(zc[:, 3], y + WINDOW)
        zc = zc[zc[:, 3] > zc[:, 1]]
        G = truth.window(zc) if len(zc) else []
        prepared = []
        for e, q, curve in cands:
            c = None
            if curve is not None:
                parts = arrays([None if p is None else [p[0], p[1] + y] for p in curve])
                c = metric._prepare(parts, zc) if parts and len(zc) else None
            prepared.append(c)
        F = np.zeros((len(cands), len(G)))
        for i, c in enumerate(prepared):
            for j, g in enumerate(G):
                if c is not None:
                    F[i, j] = metric._pair_f(c, g)
        matched = np.zeros(len(cands))
        if F.size:
            r, c = linear_sum_assignment(-F)
            matched[r] = F[r, c]
        for i, (e, q, curve) in enumerate(cands):
            # a candidate that leaves nothing inside the zone costs nothing and is not a training example
            rows.append((e, q, 0 if curve is None else length(curve), matched[i], F[i].max() if F.shape[1] else 0,
                         prepared[i] is not None, len(G)))
    return key, np.array(rows, float).reshape(-1, 7)


def tables(directory, ids):
    with ProcessPoolExecutor(4) as pool:
        return dict(pool.map(well_table, [(directory, key) for key in ids]))


def write(directory, out, ids, threshold, min_length, score=None, oracle=None, same=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for key in ids:
        table = json.loads((Path(directory) / f"{key}.cand.json").read_text())
        if oracle is not None:  # diagnostic only: keep exactly the candidates the annotation matches
            flags = iter(oracle[key][:, 3] >= .5)
            table = [(y, [(1, 1, c) if next(flags) else (0, 0, c) for e, q, c in cands]) for y, cands in table]
        cell = json.dumps(choose(table, threshold, min_length, score, same), separators=(",", ":"), allow_nan=False)
        validate_cell(key, cell)
        (out / f"{key}.json").write_text(cell)


class Calibration:
    """exists*quality -> probability of being a counted pair, one isotonic curve per scan mode."""

    def __init__(self, models):
        self.models = models

    def scorer(self, mode):
        model = self.models.get(mode, self.models["all"])
        return lambda e, q: float(model.predict([e * q])[0])


def fit(directory, ids, path):
    data = tables(directory, ids)
    models = {}
    for mode in ("all", "rgb", "bilevel", "palette"):
        rows = [data[k] for k in ids if mode == "all" or wells.meta(k)["mode"] == mode]
        rows = np.concatenate(rows) if rows else np.zeros((0, 7))
        rows = rows[rows[:, 5] > 0]
        if len(rows) < 200:
            continue
        models[mode] = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(rows[:, 0] * rows[:, 1], rows[:, 3] >= .5)
        print(mode, len(rows), "candidates, counted", round(float((rows[:, 3] >= .5).mean()), 3))
    joblib.dump(Calibration(models), path)


def one(job):
    directory, key, threshold, min_length, same = job
    write(directory, f"tmp_select_{same}", [key], threshold, min_length, same=same)


def sweep(directory, ids, calibration, min_length, sames=None, thresholds=(.2, .3, .35, .4, .45, .5, .55, .6)):
    if sames:
        for same in sames:
            for threshold in thresholds:
                with ProcessPoolExecutor(4) as pool:
                    list(pool.map(one, [(directory, key, threshold, min_length, same) for key in ids]))
                print("threshold", threshold, "same", same)
                evaluate.report(f"tmp_select_{same}", ids, brief=True)
        return
    cal = joblib.load(calibration) if calibration else None
    data = tables(directory, ids)
    write(directory, "tmp_select", ids, .5, 0, oracle=data)
    print("ORACLE selection (uses the annotation; an upper bound for these candidates, not a result)")
    evaluate.report("tmp_select", ids)
    for threshold in (.2, .3, .35, .4, .45, .5, .55, .6):
        for key in ids:
            score = cal.scorer(wells.meta(key)["mode"]) if cal else None
            write(directory, "tmp_select", [key], threshold, min_length, score)
        print("threshold", threshold, "calibrated" if cal else "raw exists*quality")
        evaluate.report("tmp_select", ids, brief=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["fit", "sweep", "write"])
    parser.add_argument("directory")
    parser.add_argument("--ids", required=True)
    parser.add_argument("--calibration")
    parser.add_argument("--out")
    parser.add_argument("--threshold", type=float, default=.4)
    parser.add_argument("--min-length", type=float, default=60)
    parser.add_argument("--same", type=float, nargs="*")
    parser.add_argument("--thresholds", type=float, nargs="*", default=[.2, .3, .35, .4, .45, .5, .55, .6])
    args = parser.parse_args()
    ids = Path(args.ids).read_text().split()
    if args.command == "fit":
        fit(args.directory, ids, args.calibration)
    elif args.command == "sweep":
        sweep(args.directory, ids, args.calibration, args.min_length, args.same, args.thresholds)
    else:
        cal = joblib.load(args.calibration) if args.calibration else None
        for key in ids:
            write(args.directory, args.out, [key], args.threshold, args.min_length, cal.scorer(wells.meta(key)["mode"]) if cal else None,
                  same=args.same[0] if args.same else None)
