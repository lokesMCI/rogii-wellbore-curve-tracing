"""Learned candidate ranker (Mask Scoring R-CNN idea, as in v1): P(candidate is a counted pair) from its scores,
its geometry and its relation to the better-scored candidates of the same window. Fitted on CAL wells only.

features <dir> <ids> <out.npz> : per-candidate features (+ labels when the wells are annotated)
fit <cal.npz> <model>          : gradient boosting
apply <dir> <ids> <npz> <model> <out> --threshold t : write <id>.json
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import HistGradientBoostingClassifier

import evaluate
import wells
from data import metric
from predict import validate_cell
from prepare import labels
from trace import pack
from v2predict import WINDOW, length, sampled

MODES = ("rgb", "bilevel", "palette")
FLOOR = .1


def window_features(cands, h, width, mode):
    """One row per candidate; rows of candidates that cannot be emitted are NaN."""
    n = len(cands)
    p = np.array([e * q for e, q, _ in cands])
    order = np.argsort(-p)
    curves = [sampled(c) if c is not None and p[i] >= FLOOR else None for i, (_, _, c) in enumerate(cands)]
    live = [i for i in order if curves[i] is not None]
    F = np.zeros((n, n))
    for a, i in enumerate(live):
        for j in live[a + 1:]:
            F[i, j] = F[j, i] = metric._pair_f(curves[i], curves[j])
    out = np.full((n, 20), np.nan)
    for rank, i in enumerate(live):
        e, q, _ = cands[i]
        pts = curves[i].pts
        better = [j for j in live[:rank]]
        fb = F[i, better] if better else np.zeros(1)
        fo = np.delete(F[i, live], rank) if len(live) > 1 else np.zeros(1)
        k = int(np.argmax(fb)) if better else 0
        out[i] = [e, q, p[i], len(pts), len(pts) / max(h, 1), np.ptp(pts[:, 0]) / width, pts[:, 0].mean() / width,
                  np.ptp(pts[:, 1]) / max(h, 1), rank, len(live), (p[live] >= .5).sum(),
                  fb.max(), p[better[k]] if better else 0, (fb >= .5).sum(), (fb >= .9).sum(), fo.max(), (fo >= .5).sum(),
                  np.sort(fb)[-2] if len(fb) > 1 else 0, MODES.index(mode), h]
    return out, curves


def well(job):
    directory, key, annotated = job
    m = wells.meta(key)
    feats, target, index = [], [], []
    if annotated:
        row = labels(key)
        zone = metric._parse_zone(row["zone"])
        truth = metric._Parts(metric._parse_curves(row["curves"], ValueError, key))
    for w, (y, cands) in enumerate(json.loads((Path(directory) / f"{key}.cand.json").read_text())):
        h = min(WINDOW, m["height"] - y)
        f, curves = window_features(cands, h, m["width"], m["mode"])
        t = np.full(len(cands), np.nan)
        if annotated:
            zc = zone.copy()
            zc[:, 1] = np.maximum(zc[:, 1], y)
            zc[:, 3] = np.minimum(zc[:, 3], y + WINDOW)
            zc = zc[zc[:, 3] > zc[:, 1]]
            G = truth.window(zc) if len(zc) else []
            if G:
                inside = []
                for i, (_, _, c) in enumerate(cands):
                    parts = [a + [0, y] for a in __import__("v2select").arrays(c)] if c is not None and not np.isnan(f[i, 0]) else []
                    inside.append(metric._prepare(parts, zc) if parts else None)
                M = np.array([[metric._pair_f(c, g) if c is not None else 0 for g in G] for c in inside]).reshape(len(cands), len(G))
                # ties between near-identical candidates go to the better-scored one
                bonus = np.nan_to_num(f[:, 2])[:, None] * 1e-3 * (M >= .5)
                r, c = linear_sum_assignment(-(M + bonus))
                for i in range(len(cands)):
                    if inside[i] is not None:
                        t[i] = 0
                t[r[M[r, c] >= .5]] = 1
        feats.append(f)
        target.append(t)
        index.append(np.column_stack([np.full(len(cands), w), np.arange(len(cands))]))
    cat = lambda parts, shape: np.concatenate(parts) if parts else np.zeros(shape)
    return key, cat(feats, (0, 20)), cat(target, 0), cat(index, (0, 2))


def features(directory, ids, out, annotated=True):
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(well, [(directory, key, annotated) for key in ids]))
    np.savez_compressed(out, keys=np.concatenate([[k] * len(f) for k, f, _, _ in rows]),
                        x=np.concatenate([f for _, f, _, _ in rows]), y=np.concatenate([t for _, _, t, _ in rows]),
                        index=np.concatenate([i for _, _, _, i in rows]))


def fit(table, path):
    data = np.load(table)
    use = ~np.isnan(data["y"]) & ~np.isnan(data["x"][:, 0])
    x, y = data["x"][use], data["y"][use]
    # equal weight per scan mode share of the test set
    mode = x[:, 18].astype(int)
    share = np.array([.624, .192, .184])
    weight = share[mode] / np.bincount(mode, minlength=3)[mode]
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=.05, max_leaf_nodes=31, l2_regularization=1.0,
                                           categorical_features=[18], random_state=0)
    model.fit(x, y, sample_weight=weight * len(x))
    joblib.dump(model, path)
    print("candidates", len(x), "positive", y.mean().round(3))


def apply(directory, ids, table, model, out, threshold, min_length=60):
    data = np.load(table)
    model = joblib.load(model)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    ok = ~np.isnan(data["x"][:, 0])
    prob = np.zeros(len(ok))
    prob[ok] = model.predict_proba(data["x"][ok])[:, 1]
    for key in ids:
        rows = data["keys"] == key
        score = {(int(w), int(i)): s for (w, i), s in zip(data["index"][rows], prob[rows])}
        windows = []
        for w, (y, cands) in enumerate(json.loads((Path(directory) / f"{key}.cand.json").read_text())):
            windows.append((y, [c for i, (_, _, c) in enumerate(cands)
                                if c is not None and score.get((w, i), 0) >= threshold and length(c) >= min_length]))
        cell = json.dumps(pack(windows), separators=(",", ":"), allow_nan=False)
        validate_cell(key, cell)
        (out / f"{key}.json").write_text(cell)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["features", "fit", "apply", "sweep"])
    parser.add_argument("args", nargs="+")
    parser.add_argument("--threshold", type=float, default=.5)
    parser.add_argument("--test", action="store_true")
    a = parser.parse_args()
    if a.command == "features":
        features(a.args[0], Path(a.args[1]).read_text().split(), a.args[2], annotated=not a.test)
    elif a.command == "fit":
        fit(*a.args)
    elif a.command == "apply":
        apply(a.args[0], Path(a.args[1]).read_text().split(), a.args[2], a.args[3], a.args[4], a.threshold)
    else:
        ids = Path(a.args[1]).read_text().split()
        for threshold in (.3, .4, .45, .5, .55, .6, .7):
            apply(a.args[0], ids, a.args[2], a.args[3], "tmp_rank", threshold)
            print("ranker threshold", threshold)
            evaluate.report("tmp_rank", ids, brief=True)
