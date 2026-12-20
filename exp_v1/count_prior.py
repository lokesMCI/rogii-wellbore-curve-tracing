"""count-prior selector. Well-level curve-count prior + x-persistence support.
N = median over the well's windows of #candidates with exists*quality >= 0.4 (length >= 60).
Per window, rank candidates by score; keep when
    s + C*(sup-0.5) - A*max(rank-N-0.5, 0) + B*(rank<=N) >= THR
sup = share of the well's other windows holding a candidate (s>=0.4) whose median x is within TOL px.
Parameters (TOL, C, A, B, THR) are chosen per fold on the other four folds by fit() (grid, test-mix Curve-PQ
computed from kit.truth_f); PARAMS below is the result of that fit (the same tuple won in all 5 folds).
"""
import numpy as np
import kit

T0, MINLEN = .4, 60
GRID = [(tol, c, a, b, thr) for tol in (15, 40, 100) for c in (0, .1, .2, .4, .7) for a in (0, .2, 1)
        for b in (0, .1) for thr in (.3, .35, .4, .45, .5)]
PARAMS = {f: (15, .1, 1, .1, .45) for f in range(5)}   # fold -> params fitted on the other folds


def _prep(key):
    """Per window: (y, cands, s, ok, rank, medx); and well count N."""
    W = []
    for y, cands in kit.candidates(key):
        s = np.array([e * q for e, q, c in cands], float)
        ok = np.array([c is not None and kit.length(c) >= MINLEN for e, q, c in cands], bool)
        mx = np.array([np.median([p[0] for p in c if p is not None]) if c else np.nan for e, q, c in cands], float)
        r = np.empty(len(s))
        r[np.argsort(-np.where(ok, s, -1), kind="stable")] = np.arange(1, len(s) + 1)
        W.append((y, cands, s, ok, r, mx))
    N = np.median([((s >= T0) & ok).sum() for y, c, s, ok, r, mx in W]) if W else 0
    return W, N


def _support(W, tol):
    xs = [np.sort(mx[(s >= T0) & ok]) for y, c, s, ok, r, mx in W]
    out = []
    for i, (y, c, s, ok, r, m) in enumerate(W):
        cnt, n = np.zeros(len(m)), 0
        for j, x in enumerate(xs):
            if j == i:
                continue
            n += 1
            if len(x) == 0:
                continue
            k = np.searchsorted(x, m)
            lo = np.abs(x[np.clip(k - 1, 0, len(x) - 1)] - m)
            hi = np.abs(x[np.clip(k, 0, len(x) - 1)] - m)
            cnt += np.minimum(lo, hi) <= tol
        out.append(np.nan_to_num(cnt / n) if n else np.full(len(m), .5))
    return out


def _keep(W, N, sup, c, a, b, thr):
    out = []
    for (y, cands, s, ok, r, mx), sp in zip(W, sup):
        d = r - N
        out.append((s + c * (sp - .5) - a * np.maximum(d - .5, 0) + b * (d <= 0) >= thr) & ok)
    return out


def select(key, params=None):
    tol, c, a, b, thr = params or PARAMS[kit.FOLDS[key]]
    W, N = _prep(key)
    keeps = _keep(W, N, _support(W, tol), c, a, b, thr)
    return [(w[0], [w[1][i][2] for i in np.flatnonzero(k)]) for w, k in zip(W, keeps)]


def fit(wells=None, n_jobs=8):
    """Grid search per fold on the other folds. Uses annotations only as targets (kit.truth_f). Slow (~10 min)."""
   
    import metric
    from joblib import Parallel, delayed
    from scipy.optimize import linear_sum_assignment

    def _valid(key):
        zone = metric._parse_zone(kit.labels(key)["zone"])
        out = []
        for y, cands in kit.candidates(key):
            zc = zone.copy()
            zc[:, 1] = np.maximum(zc[:, 1], y)
            zc[:, 3] = np.minimum(zc[:, 3], y + kit.WINDOW)
            zc = zc[zc[:, 3] > zc[:, 1]]
            v = np.zeros(len(cands), bool)
            for i, (e, q, curve) in enumerate(cands):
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
                v[i] = bool(parts) and metric._prepare(parts, zc) is not None
            out.append(v)
        return out

    def one(key):
        W, N = _prep(key)
        Fs, V = [F for y, F in kit.truth_f(key)], _valid(key)
        sups = {tol: _support(W, tol) for tol in {g[0] for g in GRID}}
        res = []
        for tol, c, a, b, thr in GRID:
            vals = []
            for F, v, k in zip(Fs, V, _keep(W, N, sups[tol], c, a, b, thr)):
                if F.shape[1] == 0:
                    continue
                G = F[k & v]
                if len(G) == 0:
                    vals.append(0.)
                    continue
                r, cc = linear_sum_assignment(-G)
                okp = G[r, cc] >= .5
                p = okp.sum()
                vals.append(G[r, cc][okp].sum() / (p + .5 * (F.shape[1] - p) + .5 * (len(G) - p)))
            res.append(np.mean(vals) if vals else np.nan)
        return res

    wells = list(wells or kit.WELLS)
    M = np.array(Parallel(n_jobs=n_jobs)(delayed(one)(k) for k in wells)).T      # (grid, wells)
    modes = np.array([kit.mode(k) for k in wells])
    folds = np.array([kit.FOLDS[k] for k in wells])
    for f in range(5):
        tr = folds != f
        PARAMS[f] = GRID[int(np.argmax([kit.mixed(m[tr], modes[tr]) for m in M]))]
    return PARAMS


if __name__ == "__main__":
    import sys
    if "fit" in sys.argv:
        print(fit())
    for key in kit.WELLS:
        kit.write("pred_baseline", key, kit.baseline(key))
        kit.write("pred_count_prior", key, select(key))
    base = kit.score("pred_baseline")
    new = kit.score("pred_count_prior")
    kit.paired(new, base)
