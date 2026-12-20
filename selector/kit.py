"""Selection kit: everything needed to turn the model's candidate curves into predictions and score them
with the official competition metric. No GPU and no torch needed (numpy, pandas, scipy, joblib only).

Data layout (all relative to this file):
  cand_a60/<id>.cand.json   candidates of the 60%-trained checkpoint  (the one test candidates already exist for)
  cand_a100/<id>.cand.json  candidates of the fully trained checkpoint (same wells; for ensembling / consensus)
  labels/<id>.csv           annotation (columns id, curves, zone) - NEVER use it as an input feature at prediction time
  modes.json                id -> {"mode": rgb|bilevel|palette, "width": native px, "height": native px}
  wells.txt                 the 336 wells you may use;  folds.json  id -> fold 0..4 (fixed, stratified by scan mode)

  cand_a60/<id>.feat.json   mask evidence per candidate (see features()),  cand_a60/<id>.emb.npz  query embeddings

A candidate file is a list of windows [y, cands]: y is the native top row of a 1,600-row scoring window and
cands is a list of [exists, quality, curve]. exists and quality are the model's two sigmoid scores for one
query (candidates with exists*quality < 0.15 were not dumped). curve is a list of [x, y_local] points in
NATIVE pixels with y_local relative to the window top (add y for image coordinates) and null between
disjoint pieces, or null when the mask traced to nothing. Points come every 2 native rows.
"""
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

import metric

ROOT = Path(__file__).parent
WINDOW = 1600
MIX = {"rgb": .624, "bilevel": .192, "palette": .184}
MODES = json.loads((ROOT / "modes.json").read_text())
WELLS = (ROOT / "wells.txt").read_text().split()
FOLDS = json.loads((ROOT / "folds.json").read_text())
csv.field_size_limit(10 ** 9)


def mode(key):
    return MODES[key]["mode"]


def labels(key):
    with (ROOT / "labels" / f"{key}.csv").open() as file:
        return next(csv.DictReader(file))


def candidates(key, checkpoint="a60"):
    return json.loads((ROOT / f"cand_{checkpoint}" / f"{key}.cand.json").read_text())


FEATURES = ["mask_prob", "area", "stability", "argmax_share", "overlapped_share", "ink_prob", "ink_share",
            "owned_share", "query", "tile_left", "seam_left", "seam_right"]


def features(key, checkpoint="a60"):
    """Mask evidence, aligned with candidates(): one array (candidates, 12) per window, columns FEATURES:
    mask_prob mean mask probability inside the mask (>0.5); area mask pixels at half resolution; stability IoU of
    the mask at thresholds .65 and .35; argmax_share share of its pixels where it is the strongest of all 64
    queries; overlapped_share share of its pixels also claimed by a query with higher exists*quality; ink_prob
    mean of the model's ink head inside the mask; ink_share share of the tile's ink pixels it covers; owned_share
    share of its area inside the columns its tile owns (scans wider than 2,560 px are cut into 2,560-px tiles with
    512 px overlap, each tile owns its columns up to mid-overlap and a curve crossing a seam becomes two
    candidates); query index 0..63; tile_left native left column of the tile; seam_left / seam_right share of area
    within 256 native px of the tile's left / right seam."""
    return [np.array(f, float).reshape(-1, len(FEATURES))
            for f in json.loads((ROOT / f"cand_{checkpoint}" / f"{key}.feat.json").read_text())]


def embeddings(key, checkpoint="a60"):
    """Per window, (candidates, 65) float16: the query's mask embedding (64 dims + bias) from the last decoder layer."""
    z = np.load(ROOT / f"cand_{checkpoint}" / f"{key}.emb.npz")
    return [z[f"arr_{i}"] for i in range(len(z.files))]


def length(curve):
    total, prev = 0., None
    for p in curve:
        if p is not None and prev is not None:
            total += ((p[0] - prev[0]) ** 2 + (p[1] - prev[1]) ** 2) ** .5
        prev = p
    return total


def pack(windows):
    """[(y, [curve, ...]), ...] with window-local curves -> the well's submission curves (image coordinates).
    Curves of different windows share slots; the metric scores each window separately, so this is lossless."""
    slots = []
    for y, predictions in windows:
        predictions = sorted(predictions, key=lambda c: next(p[0] for p in c if p is not None))
        for i, curve in enumerate(predictions):
            if len(slots) <= i:
                slots.append([])
            if slots[i]:
                slots[i].append(None)
            slots[i].extend(None if p is None else [int(p[0]), int(p[1]) + y] for p in curve)
    return slots


def write(directory, key, windows):
    """Write one well's prediction. windows: [(y, [kept window-local curve, ...]), ...]."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    cell = json.dumps(pack(windows), separators=(",", ":"), allow_nan=False)
    metric._parse_curves(cell, metric.ParticipantVisibleError, key)  # the official parser must accept it
    (directory / f"{key}.json").write_text(cell)


def baseline(key, threshold=.4, min_length=60, checkpoint="a60"):
    """The current production rule: keep a candidate when exists*quality >= threshold."""
    return [(y, [c for e, q, c in cands if c is not None and e * q >= threshold and length(c) >= min_length])
            for y, cands in candidates(key, checkpoint)]


def mixed(values, modes):
    values, modes = np.asarray(values, float), np.asarray(modes)
    present = [m for m in MIX if (modes == m).any()]
    return sum(MIX[m] * values[modes == m].mean() for m in present) / sum(MIX[m] for m in present)


def score(directory, ids=None, quiet=False):
    """Official metric of <directory>/<id>.json. Returns a DataFrame (Curve-PQ, paired, missed, spurious, mode)
    and prints per-mode means and the test-mix weighted mean (THE number to report)."""
    ids = list(ids or WELLS)
    sol = pd.DataFrame([labels(key) for key in ids])
    sub = pd.DataFrame({"id": ids, "curves": [(Path(directory) / f"{key}.json").read_text() for key in ids]})
    result = metric.score_per_well(sol, sub, "id", n_jobs=4, details=True)
    frame = pd.DataFrame.from_dict(result, orient="index", columns=["Curve-PQ", "paired", "missed", "spurious"]).loc[ids]
    frame["mode"] = [mode(k) for k in ids]
    if not quiet:
        print(frame.groupby("mode").mean(numeric_only=True).round(4).to_string())
        print(f"wells {len(ids)}  test-mix Curve-PQ {mixed(frame['Curve-PQ'], frame['mode']):.4f}  "
              f"missed {mixed(frame['missed'], frame['mode']):.3f}  spurious {mixed(frame['spurious'], frame['mode']):.3f}")
    return frame


def paired(new, base, rounds=2000, seed=0):
    """Paired bootstrap of the test-mix difference between two score() frames over the same wells."""
    delta, modes = (new["Curve-PQ"] - base["Curve-PQ"]).to_numpy(), new["mode"].to_numpy()
    rng = np.random.default_rng(seed)
    index = [np.flatnonzero(modes == m) for m in MIX if (modes == m).any()]
    out = []
    for _ in range(rounds):
        pick = np.concatenate([rng.choice(i, len(i)) for i in index])
        out.append(mixed(delta[pick], modes[pick]))
    low, high = np.percentile(out, [2.5, 97.5])
    print(f"difference {mixed(delta, modes):+.4f}  95% CI [{low:+.4f}, {high:+.4f}]  better {(delta > 0).sum()} worse {(delta < 0).sum()}")
    return mixed(delta, modes), low, high


def truth_f(key, checkpoint="a60"):
    """TRAINING TARGETS ONLY. For every window, the metric F of each candidate against each annotated curve:
    list of (y, F) with F of shape (candidates, annotated curves in that window). Use it to build labels for a
    learned selector (fit on other folds than the one you predict), never as a feature."""
    from scipy.optimize import linear_sum_assignment  # noqa: F401  (handy for callers)
    row = labels(key)
    zone = metric._parse_zone(row["zone"])
    truth = metric._Parts(metric._parse_curves(row["curves"], ValueError, key))
    out = []
    for y, cands in candidates(key, checkpoint):
        zc = zone.copy()
        zc[:, 1] = np.maximum(zc[:, 1], y)
        zc[:, 3] = np.minimum(zc[:, 3], y + WINDOW)
        zc = zc[zc[:, 3] > zc[:, 1]]
        G = truth.window(zc) if len(zc) else []
        F = np.zeros((len(cands), len(G)))
        for i, (e, q, curve) in enumerate(cands):
            if curve is None or not len(zc):
                continue
            parts, part = [], []
            for p in list(curve) + [None]:
                if p is None:
                    if len(part) >= 2:
                        parts.append(np.array(part, float))
                    part = []
                else:
                    part.append([p[0], p[1] + y])
            c = metric._prepare(parts, zc) if parts else None
            for j, g in enumerate(G):
                if c is not None:
                    F[i, j] = metric._pair_f(c, g)
        out.append((y, F))
    return out


if __name__ == "__main__":
    for key in WELLS:
        write("pred_baseline", key, baseline(key))
    score("pred_baseline")

