"""Tile seams (scans wider than 2,560 px). Two steps, applied only to windows whose candidates come from >1 tile:
1. ownership by polyline: the seam between adjacent tiles is the middle of their ACTUAL overlap (the last tile is
   right-aligned, so the overlap is far wider than the nominal 512 px); a candidate is kept only if at least OWN of
   its points lie in the columns its tile owns.
2. stitch: kept candidates of different tiles that agree (|dx| <= TOL on >= SHARE of >= MINROWS common rows) are
   joined into one curve (the higher-scored one plus the rows only the other covers).
Constants are chosen out-of-fold by fit() (kit.FOLDS)."""
import numpy as np
import kit

TILE = 2560
MINROWS = 20
GRID = [(own, tol, share) for own in (0., .3, .5, .7) for tol, share in ((0, 2.), (8, .5), (16, .5), (8, .8))]
DEFAULT = (.5, 8, .5)          # a-priori constants, used when nothing is fitted
PARAMS = {}                    # well -> constants fitted on the other folds (filled by fit())


def rows(curve):
    return {p[1]: p[0] for p in curve if p is not None}


def agree(a, b, tol):
    common = a.keys() & b.keys()
    if not common:
        return 0, 0.
    return len(common), sum(abs(a[y] - b[y]) <= tol for y in common) / len(common)


def join(primary, other):
    have = set(rows(primary))
    out, run = list(primary), []
    for p in list(other) + [None]:
        if p is None or p[1] in have:
            if len(run) >= 2:
                out.append(None)
                out.extend(run)
            run = []
        else:
            run.append(p)
    return out


def owned(curve, tile, lefts):
    """Share of the curve's points inside the columns owned by `tile` (seams at the middle of the real overlaps)."""
    i = lefts.index(tile)
    lo = -np.inf if i == 0 else (lefts[i] + lefts[i - 1] + TILE) / 2
    hi = np.inf if i == len(lefts) - 1 else (lefts[i + 1] + lefts[i] + TILE) / 2
    x = np.array([p[0] for p in curve if p is not None], float)
    return float(((x >= lo) & (x < hi)).mean()) if len(x) else 0.


def select(key, params=None, threshold=.4, min_length=60):
    own, tol, share = params or PARAMS.get(key, DEFAULT)
    feats = kit.features(key)
    lefts = sorted({t for f in feats for t in f[:, 9]})
    out = []
    for (y, cands), feat in zip(kit.candidates(key), feats):
        keep = [(e * q, c, f[9]) for (e, q, c), f in zip(cands, feat)
                if c is not None and e * q >= threshold and kit.length(c) >= min_length]
        if len(lefts) < 2:
            out.append((y, [c for _, c, _ in keep]))
            continue
        keep = sorted((k for k in keep if owned(k[1], k[2], lefts) >= own), key=lambda k: -k[0])
        merged = []                                   # [curve, tiles, row map]
        for s, c, t in keep:
            r, host = rows(c), None
            for m in merged:
                if t in m[1]:
                    continue                          # same tile: never merged (real curves coincide)
                n, a = agree(m[2], r, tol)
                if n >= MINROWS and a >= share:
                    host = m
                    break
            if host is None:
                merged.append([list(c), {t}, dict(r)])
            else:
                host[0] = join(host[0], c)
                host[1].add(t)
                for yy, xx in r.items():
                    host[2].setdefault(yy, xx)
        out.append((y, [m[0] for m in merged]))
    return out


def tiled_wells():
    return [k for k in kit.WELLS if len({t for f in kit.features(k) for t in f[:, 9]}) > 1]


def fit(directory="pred_seam_grid"):
    """Leave-one-fold-out choice of the constants: each tiled well gets the grid point with the best mean
    Curve-PQ over the tiled wells of the OTHER folds. Returns (PARAMS, grid score table)."""
    import pandas as pd
    tiled = tiled_wells()
    table = {}
    for g in GRID:
        for k in tiled:
            kit.write(directory, k, select(k, params=g))
        table[g] = kit.score(directory, tiled, quiet=True)["Curve-PQ"]
    table = pd.DataFrame(table)
    for fold in sorted(set(kit.FOLDS.values())):
        inside = [k for k in tiled if kit.FOLDS[k] == fold]
        outside = [k for k in tiled if kit.FOLDS[k] != fold]
        if inside:
            best = table.loc[outside].mean().idxmax() if outside else DEFAULT
            for k in inside:
                PARAMS[k] = tuple(best)
    return PARAMS, table


if __name__ == "__main__":
    import shutil, sys
    params, table = fit()
    print(table.T.round(4).to_string())
    print(params)
    if not (kit.ROOT / "pred_baseline").exists():
        for key in kit.WELLS:
            kit.write("pred_baseline", key, kit.baseline(key))
    for key in kit.WELLS:
        kit.write("pred_seam", key, select(key))
    base = kit.score("pred_baseline")
    new = kit.score("pred_seam")
    kit.paired(new, base)
    t = tiled_wells()
    print("tiled wells:", base.loc[t, "Curve-PQ"].round(4).tolist(), "->", new.loc[t, "Curve-PQ"].round(4).tolist())
    print("tiled mean %.4f -> %.4f ; untiled mean %.4f" % (base.loc[t, "Curve-PQ"].mean(), new.loc[t, "Curve-PQ"].mean(),
                                                         base.drop(t)["Curve-PQ"].mean()))
    base.to_pickle("base.pkl"); new.to_pickle("new.pkl")
