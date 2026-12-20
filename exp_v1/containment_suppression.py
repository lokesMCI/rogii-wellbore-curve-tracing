"""Asymmetric containment suppression on top of the production rule.
Keep candidates with exists*quality >= 0.4 (and length >= 60) in score order; drop B when a better-scored kept A
has >= T of B's resampled points within 4 px AND rows(B) < R * rows(A)  (R = inf: no span condition).
(T, R) are chosen per fold on the other 4 folds (see sweep.py / sweep2.py); CHOSEN holds the fold -> (T, R) result.
Usage: python best.py   -> writes pred_best/ and prints official score + paired bootstrap vs baseline."""
import numpy as np
from scipy.spatial import cKDTree
import kit, metric

CHOSEN = {0: (0.98, 1e9), 1: (0.98, 1e9), 2: (0.98, 1e9), 3: (0.98, 1e9), 4: (0.98, 1e9)}   # fold -> (T, R), fitted out-of-fold
TEST = (0.98, 1e9)        # constants for test wells (all folds agree)
TOL = 4.0


def _geom(curve):
    parts, part = [], []
    for p in list(curve) + [None]:
        if p is None:
            if len(part) >= 2:
                parts.append(np.array(part, float))
            part = []
        else:
            part.append(p)
    if not parts:
        return None
    pts = np.concatenate([metric._sample(a) for a in parts])
    return pts, len(np.unique(np.round(pts[:, 1]).astype(int)))


def suppress(cands, T, R, threshold=.4, min_length=60):
    """cands: [exists, quality, curve] of one window -> kept curves."""
    order = sorted((i for i, (e, q, c) in enumerate(cands) if c is not None and e * q >= threshold
                    and kit.length(c) >= min_length), key=lambda i: -cands[i][0] * cands[i][1])
    kept = []                                    # (points, rows, tree, curve)
    for i in order:
        g = _geom(cands[i][2])
        if g is None:
            kept.append((None, 0, None, cands[i][2]))
            continue
        pts, rows = g
        drop = False
        for apts, arows, atree, _ in kept:
            if atree is None or not rows < R * arows:
                continue
            d, _ = atree.query(pts, distance_upper_bound=TOL + 1e-9)
            if np.isfinite(d).mean() >= T:
                drop = True
                break
        if not drop:
            kept.append((pts, rows, cKDTree(pts), cands[i][2]))
    return [k[3] for k in kept]


def select(key):
    T, R = CHOSEN.get(kit.FOLDS.get(key), TEST)
    return [(y, suppress(cands, T, R)) for y, cands in kit.candidates(key)]


if __name__ == "__main__":
    from joblib import Parallel, delayed
    out = Parallel(n_jobs=8)(delayed(select)(k) for k in kit.WELLS)
    for key, w in zip(kit.WELLS, out):
        kit.write("pred_best", key, w)
    new = kit.score("pred_best")
    base = kit.score("pred_baseline")
    kit.paired(new, base)
