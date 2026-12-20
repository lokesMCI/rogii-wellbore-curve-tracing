"""Per-scan-mode threshold on exists*quality (min length stays 60), chosen out-of-fold.
select(key) uses the thresholds fitted on the four folds that do not contain the well (honest OOF);
select(key, final=True) / FINAL uses thresholds fitted on all 336 wells (what to ship for test wells).
Fitting uses a fast replica of the metric built from annotations as targets only (window F matrices)."""
import json
import numpy as np
from scipy.optimize import linear_sum_assignment
from joblib import Parallel, delayed
import kit, metric

GRID = [round(t, 2) for t in np.arange(.30, .621, .02)]
MIN_LENGTH = 60
CACHE = kit.ROOT / "permode_fit.json"


def _well_scores(key):
    """Proxy Curve-PQ of the well for every threshold in GRID."""
    row = kit.labels(key)
    zone = metric._parse_zone(row["zone"])
    truth = metric._Parts(metric._parse_curves(row["curves"], ValueError, key))
    per = []
    for y, cands in kit.candidates(key):
        zc = zone.copy()
        zc[:, 1] = np.maximum(zc[:, 1], y); zc[:, 3] = np.minimum(zc[:, 3], y + kit.WINDOW)
        zc = zc[zc[:, 3] > zc[:, 1]]
        G = truth.window(zc) if len(zc) else []
        if not G:
            continue
        s = np.array([e * q for e, q, _ in cands]); F = np.zeros((len(cands), len(G))); ok = np.zeros(len(cands), bool)
        for i, (_, _, curve) in enumerate(cands):
            if curve is None or kit.length(curve) < MIN_LENGTH:
                continue
            parts, part = [], []
            for p in list(curve) + [None]:
                if p is None:
                    if len(part) >= 2:
                        parts.append(np.array([[int(a), int(b) + y] for a, b in part], float))
                    part = []
                else:
                    part.append(p)
            c = metric._prepare(parts, zc) if parts else None
            if c is None:
                continue
            ok[i] = True
            F[i] = [metric._pair_f(c, g) for g in G]
        F[F < .5] = 0
        row_scores = []
        for t in GRID:
            keep = ok & (s >= t); n = int(keep.sum())
            if not n:
                row_scores.append(0.); continue
            r, c = linear_sum_assignment(-F[keep]); v = F[keep][r, c]; v = v[v >= .5]
            row_scores.append(v.sum() / (len(v) + .5 * (len(G) - len(v)) + .5 * (n - len(v))))
        per.append(row_scores)
    return np.mean(per, axis=0) if per else np.full(len(GRID), np.nan)


def fit():
    S = np.array(Parallel(n_jobs=8)(delayed(_well_scores)(k) for k in kit.WELLS))
    m = np.array([kit.mode(k) for k in kit.WELLS]); f = np.array([kit.FOLDS[k] for k in kit.WELLS])
    out = {"oof": {}, "final": {}, "curve": {}}
    for x in kit.MIX:
        out["final"][x] = GRID[int(np.nanmean(S[m == x], 0).argmax())]
        out["curve"][x] = dict(zip(map(str, GRID), np.nanmean(S[m == x], 0).round(4).tolist()))
        for k in range(5):
            out["oof"][f"{x}{k}"] = GRID[int(np.nanmean(S[(m == x) & (f != k)], 0).argmax())]
    CACHE.write_text(json.dumps(out, indent=1))
    return out


_FIT = None


def select(key, final=False):
    global _FIT
    if _FIT is None:
        _FIT = json.loads(CACHE.read_text()) if CACHE.exists() else fit()
    x = kit.mode(key)
    t = _FIT["final"][x] if final else _FIT["oof"][f"{x}{kit.FOLDS[key]}"]
    return kit.baseline(key, threshold=t, min_length=MIN_LENGTH)


if __name__ == "__main__":
    print(json.dumps(fit(), indent=1))
    for key in kit.WELLS:
        kit.write("pred_baseline", key, kit.baseline(key))
        kit.write("pred_permode", key, select(key))
    base = kit.score("pred_baseline"); new = kit.score("pred_permode")
    kit.paired(new, base)
