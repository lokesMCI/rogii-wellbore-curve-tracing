"""ranker-gbm-f: LightGBM regression of the expected matched F of each candidate, thresholded.
Result (out-of-fold, 336 wells): 0.8329 vs baseline 0.8350, CI of the difference [-0.0090, +0.0051] -> NO GAIN.  Usage: python ranker_gbm_f.py
Everything fitted for a well's fold (model, threshold) comes from the other 4 folds; the threshold is picked on
inner out-of-fold predictions inside those 4 folds (nested), with a per-window re-implementation of the metric."""
import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
from joblib import Parallel, delayed
from scipy.optimize import linear_sum_assignment

import kit
import metric

CACHE = Path(kit.ROOT) / "ranker_gbm_f_cache.pkl"
MODEI = {"rgb": 0, "bilevel": 1, "palette": 2}
NAMES = (["exists", "quality", "eq"] + kit.FEATURES
         + ["length", "span", "covered", "tortuosity", "pieces", "xmean", "xstd", "xrange", "dxmean", "ymin",
            "rank", "ncand", "n40", "n25", "smax", "mode", "width", "xrel"])
PARAMS = dict(objective="regression", learning_rate=.05, num_leaves=15, max_depth=4, min_child_samples=100,
              subsample=.8, subsample_freq=1, colsample_bytree=.8, reg_lambda=5,
              monotone_constraints=[1, 1, 1] + [0] * (len(NAMES) - 3), verbose=-1, n_jobs=8, seed=0)
ROUNDS, MIN_LENGTH = 300, 60
THRS = np.round(np.arange(.15, .651, .025), 3)


def _pieces(curve):
    out, part = [], []
    for p in list(curve or []) + [None]:
        if p is None:
            if part:
                out.append(np.array(part, float))
            part = []
        else:
            part.append(p)
    return out


def geom(curve):
    pieces = _pieces(curve)
    if not pieces:
        return [0.] * 10
    allp = np.concatenate(pieces)
    xs, ys = allp[:, 0], allp[:, 1]
    L = kit.length(curve)
    covered = sum(p[:, 1].max() - p[:, 1].min() for p in pieces)
    dx = np.concatenate([np.abs(np.diff(p[:, 0])) for p in pieces]) if len(allp) > len(pieces) else np.zeros(1)
    return [L, ys.max() - ys.min(), covered, L / (covered + 1), len(pieces), xs.mean(), xs.std(), xs.max() - xs.min(),
            dx.mean() if len(dx) else 0., ys.min()]


def well_features(key):
    """Test-time inputs only: one (candidates, len(NAMES)) array per window."""
    width, out = kit.MODES[key]["width"], []
    for (y, cands), f in zip(kit.candidates(key), kit.features(key)):
        n = len(cands)
        e = np.array([c[0] for c in cands], float)
        q = np.array([c[1] for c in cands], float)
        s = e * q
        g = np.array([geom(c[2]) for c in cands], float).reshape(n, 10)
        rank = np.argsort(np.argsort(-s)).astype(float)
        ctx = np.column_stack([rank, np.full(n, n), np.full(n, (s >= .4).sum()), np.full(n, (s >= .25).sum()),
                               np.full(n, s.max() if n else 0), np.full(n, MODEI[kit.mode(key)]), np.full(n, width),
                               g[:, 5] / width])
        out.append(np.column_stack([e, q, s, f.reshape(n, len(kit.FEATURES)), g, ctx]))
    return out


def _in_zone(key):
    """Scoring only: whether a candidate has any point in the evaluation zone of its window (else the metric ignores it)."""
    zone, out = metric._parse_zone(kit.labels(key)["zone"]), []
    for y, cands in kit.candidates(key):
        zc = zone.copy()
        zc[:, 1] = np.maximum(zc[:, 1], y)
        zc[:, 3] = np.minimum(zc[:, 3], y + kit.WINDOW)
        zc = zc[zc[:, 3] > zc[:, 1]]
        flags = np.zeros(len(cands), bool)
        for i, (e, q, curve) in enumerate(cands):
            parts = [p + [0, y] for p in _pieces(curve) if len(p) >= 2]
            flags[i] = bool(parts) and len(zc) > 0 and metric._prepare(parts, zc) is not None
        out.append(flags)
    return out


def _training_well(key):
    return key, dict(X=well_features(key), F=[F for _, F in kit.truth_f(key)], inz=_in_zone(key))


def target(F):
    """Expected matched F: F of the Hungarian-matched annotated curve when >= 0.5, else 0."""
    t = np.zeros(F.shape[0])
    if F.size:
        M = np.where(F >= .5, F, 0)
        r, c = linear_sum_assignment(-M)
        t[r] = M[r, c]
    return t


def window_score(F, keep, inz):
    keep = keep & inz
    if F.shape[1] == 0:
        return None
    if not keep.any():
        return 0.
    M = np.where(F[keep] >= .5, F[keep], 0)
    r, c = linear_sum_assignment(-M)
    return 2 * M[r, c].sum() / (F.shape[1] + keep.sum())


def proxy(data, preds, wells, thr):
    values = []
    for k in wells:
        s = [window_score(F, (p >= thr) & (x[:, NAMES.index("length")] >= MIN_LENGTH), z)
             for x, F, z, p in zip(data[k]["X"], data[k]["F"], data[k]["inz"], preds[k])]
        s = [v for v in s if v is not None]
        values.append(np.mean(s) if s else np.nan)
    ok = ~np.isnan(values)
    return kit.mixed(np.array(values)[ok], np.array([kit.mode(k) for k in wells])[ok])


def fit(data, wells):
    X = np.concatenate([x for k in wells for x in data[k]["X"]])
    Y = np.concatenate([target(F) for k in wells for F in data[k]["F"]])
    return lgb.train(PARAMS, lgb.Dataset(X, Y), ROUNDS)


def predict(model, data, wells):
    return {k: [model.predict(x) if len(x) else np.zeros(0) for x in data[k]["X"]] for k in wells}


def fit_all():
    """fold -> (model, threshold), each from the other folds only."""
    if CACHE.exists():
        data = pickle.loads(CACHE.read_bytes())
    else:
        data = dict(Parallel(n_jobs=8)(delayed(_training_well)(k) for k in kit.WELLS))
        CACHE.write_bytes(pickle.dumps(data))
    out = {}
    for f in range(5):
        train = [k for k in kit.WELLS if kit.FOLDS[k] != f]
        inner = {}
        for g in range(5):
            if g != f:
                held = [k for k in train if kit.FOLDS[k] == g]
                inner.update(predict(fit(data, [k for k in train if kit.FOLDS[k] != g]), data, held))
        scores = [proxy(data, inner, train, t) for t in THRS]
        out[f] = (fit(data, train), float(THRS[int(np.argmax(scores))]))
        print(f"fold {f}: threshold {out[f][1]} (inner proxy {max(scores):.4f})", flush=True)
    return out


MODELS = None


def select(key):
    global MODELS
    if MODELS is None:
        MODELS = fit_all()
    model, thr = MODELS[kit.FOLDS[key]]
    out = []
    for (y, cands), x in zip(kit.candidates(key), well_features(key)):
        p = model.predict(x) if len(x) else np.zeros(0)
        out.append((y, [c[2] for c, pi, xi in zip(cands, p, x)
                        if c[2] is not None and xi[NAMES.index("length")] >= MIN_LENGTH and pi >= thr]))
    return out


if __name__ == "__main__":
    for key in kit.WELLS:
        kit.write("pred_baseline", key, kit.baseline(key))
        kit.write("pred_ranker_gbm_f", key, select(key))
    base = kit.score("pred_baseline")
    new = kit.score("pred_ranker_gbm_f")
    kit.paired(new, base)
