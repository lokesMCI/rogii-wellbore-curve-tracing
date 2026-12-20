"""diag-fragments: label-free merge of candidate fragments into multi-part curves (gap-fill + optional duplicate merge).
Parameters (c, D, tb, d) per fold were chosen on the other 4 folds (CHOSEN[fold of well]); for test use TEST_PARAMS."""
import numpy as np
import kit

# fold -> (comp_min, join_dx_max, partner_min_score, dup_min or None), each chosen on the other four folds
CHOSEN = {0: (0.5, 8, 0.15, None), 1: (0.5, 8, 0.15, None), 2: (0.8, 8, 0.15, None), 3: (0.5, 8, 0.15, None), 4: (0.8, 8, 0.15, None)}
TEST_PARAMS = (0.5, 8, 0.15, None)
DIS = .1


def rowx(curve, H=kit.WINDOW + 2):
    """x per window row (nan where the curve has no point); consecutive points of a part are joined linearly."""
    x = np.full(H, np.nan, np.float32)
    prev = None
    for p in curve:
        if p is not None:
            r = int(round(p[1]))
            if 0 <= r < H:
                x[r] = p[0]
            if prev is not None and abs(p[1] - prev[1]) > 1:
                r0, r1 = sorted((int(round(prev[1])), int(round(p[1]))))
                rr = np.arange(max(r0, 0), min(r1, H - 1) + 1)
                x[rr] = np.interp(rr, *(([prev[1], p[1]], [prev[0], p[0]]) if prev[1] < p[1] else ([p[1], prev[1]], [p[0], prev[0]])))
        prev = p
    return x


def merge_window(cands, c, D, tb, d):
    eq = [e * q for e, q, _ in cands]
    ln = [kit.length(cv) if cv is not None else 0 for _, _, cv in cands]
    kept = [i for i in range(len(cands)) if cands[i][2] is not None and eq[i] >= .4 and ln[i] >= 60]
    ks = set(kept)
    idx = [i for i in range(len(cands)) if i in ks or (cands[i][2] is not None and eq[i] >= tb and ln[i] >= 20)]
    X = {i: rowx(cands[i][2]) for i in idx}
    P = {i: ~np.isnan(X[i]) for i in idx}
    par = {}

    def root(i):
        while i in par:
            i = par[i]
        return i

    for a in kept:
        ra = np.flatnonzero(P[a])
        if len(ra) < 2:
            continue
        for b in idx:
            if a == b or b in par or (eq[a], -a) < (eq[b], -b):
                continue
            nb = P[b].sum()
            if nb == 0:
                continue
            sh = P[a] & P[b]
            ex = P[b] & ~P[a]
            ag = (np.abs(X[a][sh] - X[b][sh]) <= 4).sum()
            comp, dup, dis = ex.sum() / nb, ag / nb, (sh.sum() - ag) / nb
            ok = False
            if comp >= c and dis <= DIS and ex.any():
                rb = np.flatnonzero(ex)
                k = np.clip(np.searchsorted(ra, rb), 1, len(ra) - 1)
                near = np.where(np.abs(ra[k - 1] - rb) <= np.abs(ra[k] - rb), ra[k - 1], ra[k])
                close = np.abs(near - rb) <= 10
                ok = close.any() and float(np.abs(X[a][near[close]] - X[b][rb[close]]).min()) <= D
            if not ok and d is not None and b in ks and dup >= d:
                ok = True
            if ok and root(a) != b:
                par[b] = a
    groups = {i: [i] for i in kept}
    for b in par:
        r = root(b)
        if r in groups:
            groups[r].append(b)
    out = []
    for i in kept:
        if i in par:
            continue
        curve = []
        for j in groups[i]:
            curve += ([None] if curve else []) + list(cands[j][2])
        out.append(curve)
    return out


def select(key, params=None):
    params = params or CHOSEN.get(kit.FOLDS.get(key), TEST_PARAMS)
    return [(y, merge_window(cands, *params)) for y, cands in kit.candidates(key)]


if __name__ == "__main__":
    import sys
    from joblib import Parallel, delayed
    def run(key): kit.write("pred_merge", key, select(key))
    Parallel(n_jobs=8)(delayed(run)(k) for k in kit.WELLS)
    new = kit.score("pred_merge")
    base = kit.score("pred_baseline")
    kit.paired(new, base)
