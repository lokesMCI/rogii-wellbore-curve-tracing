"""Learned candidate selector (mask-evidence + window-context GBM), out-of-fold by kit.FOLDS.
P(candidate is a counted match) from exists, quality, 12 mask-evidence features, polyline length and window/well
context; keep when P >= t, t chosen per test fold on the INNER out-of-fold predictions of the 4 training folds.
The 65-d query embedding is NOT used: adding it did not help (see report). Usage: python select_gbm.py"""
import joblib
import numpy as np
import lightgbm as lgb
from scipy.optimize import linear_sum_assignment

import kit
import metric

MODE = {"rgb": 0, "bilevel": 1, "palette": 2}
GRID = np.round(np.arange(.24, .73, .04), 2)
MIN_LENGTH = 60


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def well_features(key):
    """Test-time inputs only. Returns list per window of (n, 27) arrays, last column = long enough."""
    cands, feats = kit.candidates(key), kit.features(key)
    m, width = MODE[kit.mode(key)], kit.MODES[key]["width"]
    scores = [np.array([e * q for e, q, _ in c]) for _, c in cands]
    every = np.concatenate(scores) if scores else np.zeros(0)
    well_share = (every >= .4).mean() if len(every) else 0.
    out = []
    for (y, c), f, s in zip(cands, feats, scores):
        n = len(c)
        if n == 0:
            out.append(np.zeros((0, 27)))
            continue
        ex, q = np.array([a[0] for a in c]), np.array([a[1] for a in c])
        ln = np.array([kit.length(a[2]) if a[2] is not None else 0. for a in c])
        f = f.copy()
        f[:, 1] = np.log1p(f[:, 1])
        f[:, 9] = f[:, 9] / 2560.
        rank = (s[None, :] > s[:, None]).sum(1)
        ctx = np.c_[np.full(n, (s >= .4).sum()), np.full(n, n), rank, np.full(n, well_share), np.full(n, m == 0),
                    np.full(n, m == 1), np.full(n, m == 2), np.full(n, width / 2560.), np.full(n, s.max()),
                    np.full(n, np.sort(s)[::-1][:8].mean())]
        out.append(np.c_[_logit(ex), _logit(q), s, f, np.log1p(ln), ctx, ln >= MIN_LENGTH])
    return out


def well_targets(key):
    """TRAINING ONLY (uses annotations). Per window: label (counted in the oracle Hungarian matching), usable
    (window holds a true curve and the candidate survives the zone clip, i.e. the metric sees it), F matrix."""
    zone = metric._parse_zone(kit.labels(key)["zone"])
    out = []
    for (y, cands), (_, F) in zip(kit.candidates(key), kit.truth_f(key)):
        n = len(cands)
        lab, inz = np.zeros(n), np.zeros(n, bool)
        zc = zone.copy()
        zc[:, 1] = np.maximum(zc[:, 1], y)
        zc[:, 3] = np.minimum(zc[:, 3], y + kit.WINDOW)
        zc = zc[zc[:, 3] > zc[:, 1]]
        for i, (_, _, curve) in enumerate(cands):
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
            inz[i] = bool(parts) and metric._prepare(parts, zc) is not None
        if n and F.shape[1]:
            r, c = linear_sum_assignment(-F)
            lab[r[F[r, c] >= .5]] = 1
        out.append((lab, inz & (F.shape[1] > 0), F))
    return out


def _model():
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=.04, num_leaves=15, min_child_samples=200, subsample=.7,
                              subsample_freq=1, colsample_bytree=.5, reg_lambda=20, verbose=-1, n_jobs=8, random_state=0)


def _proxy(keep, T, wells):
    """Fast test-mix Curve-PQ of a keep mask on `wells`, from the stored F matrices (matches metric.py to ~1e-3)."""
    per, pos = [], 0
    for key in wells:
        sc = []
        for lab, usable, F in T[key]:
            k = keep[pos:pos + len(lab)] & usable
            pos += len(lab)
            if F.shape[1] == 0:
                continue
            if not k.any():
                sc.append(0.)
                continue
            G = np.where(F[k] >= .5, F[k], 0)
            r, c = linear_sum_assignment(-G)
            sc.append(2 * G[r, c].sum() / (F.shape[1] + k.sum()))
        per.append(np.mean(sc) if sc else np.nan)
    per, modes = np.array(per), np.array([kit.mode(k) for k in wells])
    ok = ~np.isnan(per)
    return kit.mixed(per[ok], modes[ok])


def fit():
    """Returns {fold: (model, threshold)}: the model/threshold to apply to wells of that fold (never trained on it)."""
    X = dict(joblib.Parallel(n_jobs=-1)(joblib.delayed(lambda k: (k, well_features(k)))(k) for k in kit.WELLS))
    T = dict(joblib.Parallel(n_jobs=-1)(joblib.delayed(lambda k: (k, well_targets(k)))(k) for k in kit.WELLS))

    def stack(wells):
        x = np.concatenate([a for k in wells for a in X[k]])
        y = np.concatenate([t[0] for k in wells for t in T[k]])
        u = np.concatenate([t[1] for k in wells for t in T[k]])
        return x, y * x[:, -1], u & (x[:, -1] > 0)

    fitted = {}
    for k in range(5):
        train = [w for w in kit.WELLS if kit.FOLDS[w] != k]
        xs, inner = stack(train)[0], []
        for j in range(5):
            if j == k:
                continue
            x, y, u = stack([w for w in train if kit.FOLDS[w] != j])
            m = _model().fit(x[u, :-1], y[u])
            inner += [(w, m.predict_proba(np.concatenate(X[w]))[:, 1] if sum(map(len, X[w])) else np.zeros(0))
                      for w in train if kit.FOLDS[w] == j]
        inner = dict(inner)
        p = np.concatenate([inner[w] for w in train])
        t = GRID[int(np.argmax([_proxy((p >= t) & (xs[:, -1] > 0), T, train) for t in GRID]))]
        x, y, u = stack(train)
        fitted[k] = (_model().fit(x[u, :-1], y[u]), float(t))
        print(f"fold {k}: threshold {t}", flush=True)
    return fitted


FITTED = None


def select(key):
    """[(y, [kept window-local curve, ...]), ...] using the model/threshold fitted without key's fold."""
    global FITTED
    if FITTED is None:
        FITTED = fit()
    model, t = FITTED[kit.FOLDS[key]]
    out = []
    for (y, cands), x in zip(kit.candidates(key), well_features(key)):
        p = model.predict_proba(x[:, :-1])[:, 1] if len(x) else []
        out.append((y, [c[2] for c, pi, ok in zip(cands, p, x[:, -1]) if ok and pi >= t]))
    return out


if __name__ == "__main__":
    for key in kit.WELLS:
        kit.write("pred_select_gbm", key, select(key))
        kit.write("pred_baseline", key, kit.baseline(key))
    new, base = kit.score("pred_select_gbm"), kit.score("pred_baseline")
    kit.paired(new, base)
