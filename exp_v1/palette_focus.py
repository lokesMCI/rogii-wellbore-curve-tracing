"""Overlap-aware threshold (experimenter: palette-focus).

Rule: keep a candidate when exists*quality >= T_LOW, except that a candidate whose mask is mostly claimed by a
stronger query (overlapped_share > U) must reach T_HIGH. (T_LOW, U, T_HIGH) is chosen on a small grid by the
test-mix Curve-PQ of the wells of the OTHER four folds (all scan modes pooled); select(key) applies the constants
fitted without key's fold. Annotations are used only inside fit() through kit.truth_f.

  python sel_overlap.py   -> fits (cached in sel_overlap_fit.json), writes pred_overlap/, prints official scores.
"""
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

import kit

J = kit.FEATURES.index("overlapped_share")
GRID = list(itertools.product([.15, .2, .25, .3, .35, .4], [.4, .5, .6, .7, .8, 2.], [.6, .7, .8, .9, 2.]))
MIN_LENGTH = 60
CACHE = kit.ROOT / "sel_overlap_fit.json"
_PARAMS = None


def keep_mask(cands, feat, params):
    t_low, u, t_high = params
    s = np.array([e * q for e, q, _ in cands], float)
    ok = np.array([c is not None and kit.length(c) >= MIN_LENGTH for _, _, c in cands], bool)
    if not len(s):
        return ok
    return ok & (s >= np.where(feat[:, J] > u, t_high, t_low))


def _valid(curve, y, zone):
    """True if the official metric would count this candidate in its window (non-empty after clipping to the zone)."""
    if curve is None:
        return False
    zc = zone.copy()
    zc[:, 1] = np.maximum(zc[:, 1], y)
    zc[:, 3] = np.minimum(zc[:, 3], y + kit.WINDOW)
    zc = zc[zc[:, 3] > zc[:, 1]]
    if not len(zc):
        return False
    parts, part = [], []
    for p in list(curve) + [None]:
        if p is None:
            if len(part) >= 2:
                parts.append(np.array(part, float))
            part = []
        else:
            part.append([p[0], p[1] + y])
    return bool(parts) and kit.metric._prepare(parts, zc) is not None


def _well_scores(key):
    """Curve-PQ of the well for every grid point (training target; mirrors the official window matching)."""
    zone = kit.metric._parse_zone(kit.labels(key)["zone"])
    cands, feats, truth = kit.candidates(key), kit.features(key), kit.truth_f(key)
    valid = [np.array([_valid(c, y, zone) for _, _, c in cs], bool) for y, cs in cands]
    out = []
    for params in GRID:
        vals = []
        for (y, cs), ft, (_, F), v in zip(cands, feats, truth, valid):
            if F.shape[1] == 0:
                continue                       # windows without an annotated curve are not scored
            keep = keep_mask(cs, ft, params) & v
            if not keep.any():
                vals.append(0.)
                continue
            M = np.where(F[keep] >= .5, F[keep], 0)
            r, c = linear_sum_assignment(-M)
            vals.append(2 * M[r, c].sum() / (keep.sum() + F.shape[1]))
        out.append(float(np.mean(vals)) if vals else float("nan"))
    return out


def fit():
    """fold -> (T_LOW, U, T_HIGH) maximising the test-mix score of the wells outside that fold."""
    if CACHE.exists():
        table = json.loads(CACHE.read_text())
    else:
        from joblib import Parallel, delayed
        table = dict(zip(kit.WELLS, Parallel(n_jobs=-1)(delayed(_well_scores)(k) for k in kit.WELLS)))
        CACHE.write_text(json.dumps(table))
    S = np.array([table[k] for k in kit.WELLS])          # (wells, grid)
    fold = np.array([kit.FOLDS[k] for k in kit.WELLS])
    modes = np.array([kit.mode(k) for k in kit.WELLS])
    params = {}
    for f in sorted(set(fold)):
        tr = fold != f
        params[int(f)] = GRID[int(np.argmax([kit.mixed(S[tr, g], modes[tr]) for g in range(len(GRID))]))]
    return params


def select(key):
    global _PARAMS
    if _PARAMS is None:
        _PARAMS = fit()
    params = _PARAMS[kit.FOLDS[key]]
    out = []
    for (y, cands), feat in zip(kit.candidates(key), kit.features(key)):
        keep = keep_mask(cands, feat, params)
        out.append((y, [c for (_, _, c), k in zip(cands, keep) if k]))
    return out


if __name__ == "__main__":
    print("fitted per fold:", fit())
    for key in kit.WELLS:
        kit.write("pred_overlap", key, select(key))
        if not (Path("pred_baseline") / f"{key}.json").exists():
            kit.write("pred_baseline", key, kit.baseline(key))
    new, base = kit.score("pred_overlap"), kit.score("pred_baseline")
    kit.paired(new, base)
    for m in kit.MIX:                                  # per-mode paired bootstrap (palette has only 24 wells)
        d = (new["Curve-PQ"] - base["Curve-PQ"])[new["mode"] == m].to_numpy()
        rng = np.random.default_rng(0)
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
        print(m, len(d), f"{base['Curve-PQ'][base['mode'] == m].mean():.4f} -> {new['Curve-PQ'][new['mode'] == m].mean():.4f}",
              f"diff {d.mean():+.4f} CI [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]")
