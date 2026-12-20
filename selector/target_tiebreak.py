"""Fit once with python eq_target.py in the kit directory. Then use select(key)."""
import os
import pickle
from collections import Counter
from functools import lru_cache
from itertools import combinations

import lightgbm as lgb
import numpy as np
from joblib import Parallel, delayed
from scipy.optimize import linear_sum_assignment

os.environ.update(CK="a100", DEPTH="3", SHIFT="1")
import kit
import production as p

p.CK = "a100"
p.SHIFT = True
kit.pack = p.fpack
CACHE = kit.ROOT / "eq_target_a100_d3.pkl"


def _targets(data):
    """F gates matching. Only exists * quality breaks duplicate ties."""
    target = np.zeros(len(data["y"]))
    weight = np.zeros(len(target))
    modes = np.empty(len(target), dtype=object)
    eq = data["X"][:, p.FEATS.index("eq")]
    for key, windows in data["win"].items():
        nw = sum(F.size > 0 for _, F in windows)
        for idx, F in windows:
            if not F.size:
                continue
            good = data["train"][idx]
            utility = np.where((F >= 0.5) & good[:, None], 1 + eq[idx, None], 0)
            r, c = linear_sum_assignment(-utility)
            target[idx[r[utility[r, c] > 0]]] = 1
            weight[idx] = 1 / nw / F.shape[1]
            modes[idx] = kit.mode(key)
    return target, weight, modes


def _train(excluded, X, fold, valid, target, weight, modes):
    held = np.isin(fold, excluded)
    train = valid & ~held
    counts = Counter(kit.mode(k) for k in kit.WELLS if kit.FOLDS[k] not in excluded)
    w = weight[train].copy()
    for mode, share in kit.MIX.items():
        w[modes[train] == mode] *= share / counts[mode]
    w /= w.mean()
    model = lgb.LGBMClassifier(
        n_estimators=300, learning_rate=0.04, max_depth=3, num_leaves=8,
        min_child_samples=200, subsample=0.7, subsample_freq=1,
        colsample_bytree=0.6, reg_lambda=10, verbose=-1, n_jobs=1, random_state=0,
    )
    model.fit(X[train], target[train], sample_weight=w)
    pred = model.predict_proba(X[held])[:, 1] if excluded else None
    return excluded, pred, model if len(excluded) < 2 else None


def fit():
    data = p._data()
    fold = data["fold"]
    targets = _targets(data)
    splits = [()] + [(f,) for f in range(5)] + list(combinations(range(5), 2))
    results = Parallel(n_jobs=7)(
        delayed(_train)(s, data["X"], fold, data["train"], *targets) for s in splits
    )
    models, thresholds = {}, {}
    inner = {f: np.zeros(len(fold)) for f in [0, 1, 2, 3, 4, "all"]}
    for excluded, pred, model in results:
        if not excluded:
            models["all"] = model
        elif len(excluded) == 1:
            f = excluded[0]
            models[f] = model
            inner["all"][fold == f] = pred
        else:
            held = np.isin(fold, excluded)
            for f in excluded:
                inner[f][held] = pred
    for f, prob in inner.items():
        keys = [k for k in kit.WELLS if kit.FOLDS[k] != f]
        scores = [p._proxy(data, data["ok"] & (prob >= t), keys) for t in p.T_GRID]
        thresholds[f] = float(p.T_GRID[np.argmax(scores)])
    with CACHE.open("wb") as file:
        pickle.dump((models, thresholds), file)
    _state.cache_clear()
    print("Thresholds", thresholds)


@lru_cache(maxsize=1)
def _state():
    with CACHE.open("rb") as file:
        return pickle.load(file)


def select(key):
    models, thresholds = _state()
    fold = kit.FOLDS.get(key, "all")
    features = p.cand_features(key)
    windows = kit.candidates(key, p.CK)
    if features.empty:
        return [(y, []) for y, _ in windows]
    prob = models[fold].predict_proba(features[p.FEATS].to_numpy(float))[:, 1]
    keep = (prob >= thresholds[fold]) & (features.ok.to_numpy() > 0)
    output = []
    offset = 0
    for y, candidates in windows:
        curves = [p.mv(c) for i, (_, _, c) in enumerate(candidates) if keep[offset + i]]
        output.append((y, curves))
        offset += len(candidates)
    return output


if __name__ == "__main__":
    fit()
