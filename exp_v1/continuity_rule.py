"""Cross-window continuity rule (ByteTrack-style two thresholds). Self-contained: imports kit only.

A candidate "continues" when one of its points within EDGE rows of the window's top (bottom) edge lies within
tol px in x of the bottom (top) edge point of a candidate of the adjacent window whose exists*quality >= tc.
Threshold on exists*quality:  t_cont if continued,  t_orphan if it touches a border that has an adjacent window
but is not continued,  t_inner if it touches no such border.
PARAMS[fold] = (tol, t_cont, t_inner, t_orphan, tc) were chosen by fit() on the four OTHER folds (grid, proxy of
the official metric built from kit.truth_f); select(key) uses the parameters of the well's own fold -> out-of-fold.
For unseen (test) wells use PARAMS_ALL (fitted on all 336 wells).
"""
import itertools
import numpy as np
import kit

EDGE = 6
PARAMS = {0: (12, .4, .5, .6, .3), 1: (6, .4, .5, .5, .3), 2: (6, .4, .6, .5, .3), 3: (12, .4, .5, .5, .3),
          4: (6, .4, .5, .5, .3)}
PARAMS_ALL = (6, .4, .5, .5, .3)


def _edges(curve):
    top, bot = [], []
    for p in curve or []:
        if p is None:
            continue
        if p[1] <= EDGE:
            top.append(p[0])
        elif p[1] >= kit.WINDOW - 2 - EDGE:
            bot.append(p[0])
    return np.array(top, float), np.array(bot, float)


def prepare(key):
    """Per window: scores, validity, edge x sets and the x-gap matrices to the adjacent windows."""
    W = []
    for y, cands in kit.candidates(key):
        W.append(dict(y=y, curves=[c for _, _, c in cands], s=np.array([e * q for e, q, _ in cands]),
                      ok=np.array([c is not None and kit.length(c) >= 60 for _, _, c in cands], bool),
                      ed=[_edges(c) for _, _, c in cands]))
    for i, w in enumerate(W):
        n = len(w["s"])
        w["touch"] = np.array([[len(e[0]) > 0, len(e[1]) > 0] for e in w["ed"]], bool).reshape(n, 2)
        w["gap"] = []
        for j, a, b, dy in ((i - 1, 0, 1, -kit.WINDOW), (i + 1, 1, 0, kit.WINDOW)):
            if not (0 <= j < len(W) and W[j]["y"] == w["y"] + dy):
                w["gap"].append(None)
                continue
            o = W[j]
            G = np.full((n, len(o["s"])), np.inf)
            for p in range(n):
                for r in range(len(o["s"])):
                    if o["ok"][r] and len(w["ed"][p][a]) and len(o["ed"][r][b]):
                        G[p, r] = np.abs(w["ed"][p][a][:, None] - o["ed"][r][b][None, :]).min()
            w["gap"].append((G, o["s"]))
    return W


def keep_masks(W, tol, t_cont, t_inner, t_orphan, tc):
    out = []
    for w in W:
        n = len(w["s"])
        cs, elig = np.zeros(n), np.zeros(n, bool)
        for a, g in enumerate(w["gap"]):
            if g is None:
                continue
            elig |= w["touch"][:, a]
            if g[0].shape[1]:
                cs = np.maximum(cs, np.where(g[0] <= tol, g[1][None, :], 0).max(1))
        t = np.where((cs >= tc) & (cs > 0), t_cont, np.where(elig, t_orphan, t_inner))
        out.append(w["ok"] & (w["s"] >= t))
    return out


def select(key, params=None):
    W = prepare(key)
    masks = keep_masks(W, *(params or PARAMS.get(kit.FOLDS.get(key), PARAMS_ALL)))
    return [(w["y"], [c for c, m in zip(w["curves"], masks_w) if m]) for w, masks_w in zip(W, masks)]


# ---------------------------------------------------------------- fitting (labels as targets only)
GRID = list(itertools.product((3, 6, 12, 25), (.2, .25, .3, .35, .4), (.3, .4, .5, .6), (.4, .5, .6, .7, .8), (.3, .5, .7, .9)))


def _proxy(key):
    """Per grid point, the well's Curve-PQ computed from kit.truth_f (candidates outside the scored zone are free)."""
    import metric
    from scipy.optimize import linear_sum_assignment
    W, TF = prepare(key), kit.truth_f(key)
    zone = metric._parse_zone(kit.labels(key)["zone"])
    inz = []
    for w in W:
        zc = zone.copy()
        zc[:, 1], zc[:, 3] = np.maximum(zc[:, 1], w["y"]), np.minimum(zc[:, 3], w["y"] + kit.WINDOW)
        zc = zc[zc[:, 3] > zc[:, 1]]
        v = np.zeros(len(w["s"]), bool)
        for i, c in enumerate(w["curves"]):
            parts, part = [], []
            for p in (list(c) if c is not None and len(zc) else []) + [None]:
                if p is None:
                    if len(part) >= 2:
                        parts.append(np.array(part, float))
                    part = []
                else:
                    part.append([p[0], p[1] + w["y"]])
            v[i] = bool(parts) and metric._prepare(parts, zc) is not None
        inz.append(v)
    res = []
    for p in GRID:
        vals = []
        for (y, F), m, z in zip(TF, keep_masks(W, *p), inz):
            if F.shape[1] == 0:
                continue
            P = np.where(F[m & z] >= .5, F[m & z], 0)
            if not len(P):
                vals.append(0.)
                continue
            r, c = linear_sum_assignment(-P)
            ok = P[r, c] >= .5
            vals.append(P[r, c][ok].sum() / (ok.sum() + .5 * (F.shape[1] - ok.sum()) + .5 * (len(P) - ok.sum())))
        res.append(np.mean(vals) if vals else np.nan)
    return res


def fit():
    """Returns ({fold: params chosen on the other folds}, params chosen on all wells). ~10 min on 8 cores."""
    from joblib import Parallel, delayed
    R = np.array(Parallel(n_jobs=8)(delayed(_proxy)(k) for k in kit.WELLS))
    modes = np.array([kit.mode(k) for k in kit.WELLS])
    folds = np.array([kit.FOLDS[k] for k in kit.WELLS])
    best = lambda sel: GRID[int(np.argmax([kit.mixed(R[sel, g], modes[sel]) for g in range(len(GRID))]))]
    return {f: best(folds != f) for f in range(5)}, best(np.ones(len(folds), bool))


if __name__ == "__main__":
    import sys
    if "fit" in sys.argv:
        print(fit())
    for key in kit.WELLS:
        kit.write("pred_baseline", key, kit.baseline(key))
        kit.write("pred_continuity", key, select(key))
    base, new = kit.score("pred_baseline"), kit.score("pred_continuity")
    kit.paired(new, base)
