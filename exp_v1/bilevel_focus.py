"""bilevel-focus selector. Non-bilevel wells: kit.baseline unchanged. Bilevel wells: keep a candidate when
  exists*quality >= (t if overlapped_share < o else t2)  and not (ink_prob < ti and x-extent < xr)  and length >= 60.
(t, o, t2, ti, xr) are grid-searched on the bilevel wells of the OTHER four folds (mean per-well Curve-PQ, computed
with the metric's own pair F and assignment), so select(key) is out-of-fold for every well.
For the test set use PARAMS_ALL = fit(all bilevel wells)."""
import itertools
import numpy as np
from scipy.optimize import linear_sum_assignment
import kit, metric

GRID = [g for g in itertools.product([.15, .2, .25, .3, .4], [.5, .7], [.5, .6, .7, 9.],
                                     [(0., 0.), (.6, 1e9), (.8, 20.), (.85, 30.), (.9, 30.)]) if g[2] >= g[0]]
BILEVEL = [k for k in kit.WELLS if kit.mode(k) == "bilevel"]
_DATA, _PARAMS = {}, {}


def _xrange(curve):
    xs = [p[0] for p in curve if p is not None]
    return max(xs) - min(xs) if xs else 0.


def _stats(cands, feat):
    """Label-free per-candidate arrays: usable, exists*quality, overlapped_share, ink_prob, x-extent."""
    feat = np.asarray(feat, float).reshape(-1, len(kit.FEATURES))
    usable = np.array([c is not None and kit.length(c) >= 60 for e, q, c in cands], bool)
    score = np.array([e * q for e, q, c in cands], float)
    extent = np.array([_xrange(c) if c is not None else 0. for e, q, c in cands], float)
    return usable, score, feat[:, 4], feat[:, 5], extent


def _keep(stats, params):
    t, o, t2, (ti, xr) = params
    usable, score, overlapped, ink, extent = stats
    return usable & (score >= np.where(overlapped < o, t, t2)) & ~((ink < ti) & (extent < xr))


def _data(key):
    """Training targets of one well: per window (label-free stats, F, valid). Labels are used here only."""
    if key in _DATA:
        return _DATA[key]
    row = kit.labels(key)
    zone = metric._parse_zone(row["zone"])
    truth = metric._Parts(metric._parse_curves(row["curves"], ValueError, key))
    out = []
    for (y, cands), feat in zip(kit.candidates(key), kit.features(key)):
        zc = zone.copy()
        zc[:, 1] = np.maximum(zc[:, 1], y)
        zc[:, 3] = np.minimum(zc[:, 3], y + kit.WINDOW)
        zc = zc[zc[:, 3] > zc[:, 1]]
        G = truth.window(zc) if len(zc) else []
        F, valid = np.zeros((len(cands), len(G))), np.zeros(len(cands), bool)
        for i, (e, q, curve) in enumerate(cands):
            if curve is None or not G:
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
            valid[i] = c is not None
            if c is not None:
                F[i] = [metric._pair_f(c, g) for g in G]
        out.append((_stats(cands, feat), np.where(F >= .5, F, 0.), valid))
    _DATA[key] = out
    return out


def _well_score(key, params):
    values = []
    for stats, F, valid in _data(key):
        if F.shape[1] == 0:
            continue
        idx = np.flatnonzero(_keep(stats, params) & valid)
        if len(idx) == 0:
            values.append(0.)
            continue
        f = F[idx]
        r, c = linear_sum_assignment(-f)
        ok = f[r, c] >= .5
        pairs = ok.sum()
        values.append(f[r, c][ok].sum() / (pairs + .5 * (F.shape[1] - pairs) + .5 * (len(idx) - pairs)))
    return float(np.mean(values)) if values else np.nan


_SCORES = {}


def fit(train_keys):
    for k in train_keys:
        if k not in _SCORES:
            _SCORES[k] = [_well_score(k, g) for g in GRID]
    scores = np.array([_SCORES[k] for k in train_keys]).T
    return GRID[int(np.nanmean(scores, axis=1).argmax())]


def params_for(key):
    fold = kit.FOLDS[key]
    if fold not in _PARAMS:
        _PARAMS[fold] = fit([k for k in BILEVEL if kit.FOLDS[k] != fold])
        print("fold", fold, "params", _PARAMS[fold], flush=True)
    return _PARAMS[fold]


def select(key, params=None):
    if kit.mode(key) != "bilevel":
        return kit.baseline(key)
    params = params or params_for(key)
    return [(y, [c for (e, q, c), k in zip(cands, _keep(_stats(cands, feat), params)) if k])
            for (y, cands), feat in zip(kit.candidates(key), kit.features(key))]


if __name__ == "__main__":
    for key in kit.WELLS:
        kit.write("pred_baseline", key, kit.baseline(key))
        kit.write("pred_bilevel", key, select(key))
    base = kit.score("pred_baseline")
    new = kit.score("pred_bilevel")
    kit.paired(new, base)
    b = new["mode"] == "bilevel"
    d = (new["Curve-PQ"] - base["Curve-PQ"])[b].to_numpy()
    rng = np.random.default_rng(0)
    boot = [rng.choice(d, len(d)).mean() for _ in range(2000)]
    print("bilevel only: %.4f -> %.4f  diff %+.4f  95%% CI [%+.4f, %+.4f]  better %d worse %d of %d" % (
        base["Curve-PQ"][b].mean(), new["Curve-PQ"][b].mean(), d.mean(), *np.percentile(boot, [2.5, 97.5]),
        (d > 0).sum(), (d < 0).sum(), len(d)))
    print("PARAMS_ALL (for the test set):", fit(BILEVEL))
