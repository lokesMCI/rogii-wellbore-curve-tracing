"""Crowded-window routing by well-level consistency ("rank cap").
Rule: K = round(median over ALL windows of the well of the number of candidates with exists*quality >= 0.4) + dl.
In each window the K best-scoring candidates are kept at threshold lo, the others only at threshold hi.
(lo, hi, dl) are fitted on the other 4 folds (kit.FOLDS) by maximising the test-mix weighted window Curve-PQ
computed from kit.truth_f (labels used as training target only).  Run: python crowded.py"""
import pickle
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment as lsa
import kit, metric

CACHE = Path(kit.ROOT / "pre.pkl")
LO = [.3, .35, .4, .45]; HI = [.4, .5, .6, .7, .8, .9, 1.01]; DL = [-1, 0, 1, 2]
GRID = [(lo, hi, dl) for lo in LO for hi in HI for dl in DL if hi >= lo]


def _one(k):
    row = kit.labels(k); zone = metric._parse_zone(row["zone"]); out = []
    for (y, cands), (_, F) in zip(kit.candidates(k), kit.truth_f(k)):
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], y); zc[:, 3] = np.minimum(zc[:, 3], y + kit.WINDOW)
        zc = zc[zc[:, 3] > zc[:, 1]]; inz = []
        for e, q, curve in cands:  # does the metric count this candidate at all (anything left inside the zone)?
            parts, part = [], []
            for p in (list(curve) if curve is not None else []) + [None]:
                if p is None:
                    if len(part) >= 2: parts.append(np.array(part, float))
                    part = []
                else: part.append([int(p[0]), int(p[1]) + y])
            inz.append(bool(parts) and len(zc) > 0 and metric._prepare(parts, zc) is not None)
        out.append(dict(s=np.array([e * q for e, q, _ in cands]), inz=np.array(inz, bool), F=F,
                        ok=np.array([c is not None and kit.length(c) >= 60 for _, _, c in cands], bool)))
    return k, out


def cache():
    if not CACHE.exists():
        from joblib import Parallel, delayed
        pickle.dump(dict(Parallel(n_jobs=-1)(delayed(_one)(k) for k in kit.WELLS)), CACHE.open("wb"))
    return pickle.load(CACHE.open("rb"))


def keep_mask(s, ok, K, lo, hi):
    """s: exists*quality, ok: traceable and long enough. Test-time rule."""
    s = np.where(ok, s, -1.); rank = np.empty(len(s), int); rank[np.argsort(-s, kind="stable")] = np.arange(len(s))
    return ok & (s >= np.where(rank < K, lo, hi))


def well_k(windows_s_ok):
    return int(round(np.median([int((ok & (s >= .4)).sum()) for s, ok in windows_s_ok])))


def _wscore(F, keep):
    Fk = F[keep]; ng = F.shape[1]; n = len(Fk)
    if n == 0: return 0.
    r, c = lsa(-Fk); m = Fk[r, c] >= .5; p = m.sum()
    return Fk[r, c][m].sum() / (p + .5 * (ng - p) + .5 * (n - p))


def fit():
    """fold -> (lo, hi, dl) fitted on the other folds."""
    P = cache(); nmode = {m: sum(kit.mode(k) == m for k in kit.WELLS) for m in kit.MIX}
    tot = np.zeros((5, len(GRID)))
    for k in kit.WELLS:
        K = well_k([(w["s"], w["ok"]) for w in P[k]]); W = [w for w in P[k] if w["F"].shape[1]]
        sc = np.array([[_wscore(w["F"], keep_mask(w["s"], w["ok"], K + dl, lo, hi) & w["inz"]) for lo, hi, dl in GRID] for w in W])
        tot[kit.FOLDS[k]] += kit.MIX[kit.mode(k)] / nmode[kit.mode(k)] * sc.mean(0)
    params = {f: GRID[int(np.argmax(tot.sum(0) - tot[f]))] for f in range(5)}
    print("fitted (lo, hi, dl) per held-out fold:", params)
    print("all-wells fit (for the test set):", GRID[int(np.argmax(tot.sum(0)))])
    return params


PARAMS = None


def select(key, params=None):
    """params=None: the out-of-fold parameters of the well's fold. For test wells pass the all-wells fit."""
    global PARAMS
    if params is None:
        if PARAMS is None: PARAMS = fit()
        params = PARAMS[kit.FOLDS[key]]
    lo, hi, dl = params; C = kit.candidates(key); pre = []
    for y, cands in C:
        s = np.array([e * q for e, q, _ in cands]); ok = np.array([c is not None and kit.length(c) >= 60 for _, _, c in cands], bool)
        pre.append((s, ok))
    K = well_k(pre) + dl
    return [(y, [cands[i][2] for i in np.flatnonzero(keep_mask(s, ok, K, lo, hi))]) for (y, cands), (s, ok) in zip(C, pre)]


if __name__ == "__main__":
    for key in kit.WELLS:
        kit.write("pred_crowded", key, select(key))
        if not (kit.ROOT / "pred_baseline" / f"{key}.json").exists(): kit.write("pred_baseline", key, kit.baseline(key))
    new = kit.score("pred_crowded"); base = kit.score("pred_baseline"); kit.paired(new, base)
