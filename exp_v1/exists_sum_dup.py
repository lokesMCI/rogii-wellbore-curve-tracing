"""exists-sum-dup: conditional duplicate rule on top of the production rule (exists*quality >= 0.4).
Walk the kept candidates of a window by descending exists*quality; drop candidate i if some already kept j has
metric F(i, j) >= F_MIN (curves prepared exactly like the metric, clipped to the window only - no zone, no labels) AND
(exists_i + exists_j < ESUM  or  overlapped_share_i >= OVL).
Constants (F_MIN, ESUM, OVL) were chosen per fold on the other 4 folds (fit()); CHOSEN holds the result, TEST the
all-wells choice to use on unseen wells.  Usage: select(key) -> [(y, [curve, ...]), ...] like kit.baseline."""
import itertools
import numpy as np
from scipy.optimize import linear_sum_assignment
import kit
import metric

OV = kit.FEATURES.index("overlapped_share")
CHOSEN = {0: (.6, 1.5, 2), 1: (.6, 1.5, 2), 2: (.6, 1.5, .97), 3: (.6, 1.5, .97), 4: (.6, 1.5, .97)}  # fold -> fitted on the other folds
TEST = (.6, 1.5, .97)
GRID = list(itertools.product([.5, .6, .7, .8, .9, .95], [0, 1.1, 1.3, 1.5, 1.7, 1.85, 2.01], [.5, .8, .9, .97, 2]))


def _prep(curve, y):
    parts, part = [], []
    for p in list(curve) + [None]:
        if p is None:
            if len(part) >= 2:
                parts.append(np.array(part, float))
            part = []
        else:
            part.append([p[0], p[1] + y])
    return metric._prepare(parts, np.array([[-1e6, y, 1e6, y + kit.WINDOW]], float)) if parts else None


def _keep(y, cands, feat, cfg, threshold=.4, min_length=60):
    """Indices of the candidates kept in one window."""
    f_min, esum, ovl = cfg
    s = np.array([e * q for e, q, c in cands])
    idx = [i for i in np.argsort(-s, kind="stable") if s[i] >= threshold and cands[i][2] is not None
           and kit.length(cands[i][2]) >= min_length]
    prepared, kept = {}, []
    for i in idx:
        drop = False
        for j in kept:
            if not (cands[i][0] + cands[j][0] < esum or feat[i, OV] >= ovl):
                continue
            for k in (i, j):
                if k not in prepared:
                    prepared[k] = _prep(cands[k][2], y)
            if prepared[i] is not None and prepared[j] is not None and metric._pair_f(prepared[i], prepared[j]) >= f_min:
                drop = True
                break
        if not drop:
            kept.append(i)
    return kept


def select(key, cfg=None):
    cfg = cfg or CHOSEN.get(kit.FOLDS.get(key), TEST)
    return [(y, [cands[i][2] for i in _keep(y, cands, feat, cfg)])
            for (y, cands), feat in zip(kit.candidates(key), kit.features(key))]


def fit(wells):
    """Pick the GRID constants maximising the test-mix Curve-PQ on `wells` (labels used here only). Slow (all GRID
    configs x wells); window scores are computed from kit.truth_f exactly as the metric does (candidates that fall
    outside the annotated zone are ignored, windows without annotation are skipped)."""
    def zone_ok(key):
        zone = metric._parse_zone(kit.labels(key)["zone"])
        out = []
        for y, cands in kit.candidates(key):
            zc = zone.copy()
            zc[:, 1] = np.maximum(zc[:, 1], y)
            zc[:, 3] = np.minimum(zc[:, 3], y + kit.WINDOW)
            zc = zc[zc[:, 3] > zc[:, 1]]
            row = []
            for e, q, c in cands:
                parts, part = [], []
                for p in list(c or []) + [None]:
                    if p is None:
                        if len(part) >= 2:
                            parts.append(np.array(part, float))
                        part = []
                    else:
                        part.append([p[0], p[1] + y])
                row.append(bool(parts) and len(zc) > 0 and metric._prepare(parts, zc) is not None)
            out.append(row)
        return out
    scores = np.zeros((len(GRID), len(wells)))
    for w, key in enumerate(wells):
        cs, fs, tf, iz = kit.candidates(key), kit.features(key), kit.truth_f(key), zone_ok(key)
        for g, cfg in enumerate(GRID):
            vals = []
            for (y, cands), feat, (_, F), ok in zip(cs, fs, tf, iz):
                if F.shape[1] == 0:
                    continue
                Fk = F[[i for i in _keep(y, cands, feat, cfg) if ok[i]]]
                r, c = linear_sum_assignment(-Fk)
                v = Fk[r, c]
                vals.append(2 * v[v >= .5].sum() / (F.shape[1] + len(Fk)))
            scores[g, w] = np.mean(vals) if vals else np.nan
    modes = np.array([kit.mode(k) for k in wells])
    best = max(range(len(GRID)), key=lambda g: kit.mixed(scores[g][~np.isnan(scores[g])], modes[~np.isnan(scores[g])]))
    return GRID[best]


if __name__ == "__main__":
    from joblib import Parallel, delayed

    def one(key):
        kit.write("pred_esd", key, select(key))
        kit.write("pred_baseline", key, kit.baseline(key))
    Parallel(n_jobs=8)(delayed(one)(k) for k in kit.WELLS)
    base, new = kit.score("pred_baseline"), kit.score("pred_esd")
    kit.paired(new, base)
