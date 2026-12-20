"""evidence-rules: keep a candidate when s >= T and (overlapped_share <= A or s >= T2), s = exists*quality.
i.e. a low threshold T for candidates whose mask is not claimed by a stronger query, a high one (T2) otherwise.
fit() chooses (T, A, T2) per fold on the other four folds (labels used only there); select(key) applies the
parameters fitted without the well's fold. FINAL = parameters fitted on all 336 wells, for test wells."""
import itertools, json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
import kit, metric

OV = kit.FEATURES.index("overlapped_share")
GRID = list(itertools.product([.15, .2, .25, .3, .35], [.3, .4, .5, .6, .7], [.5, .6, .7, .8]))
CACHE = Path(__file__).with_name("evidence_rules_params.json")
FINAL = (.25, .6, .7)          # in-sample best on all 336 wells; overwritten by fit()
PARAMS = None                  # fold -> (T, A, T2)


def keep_mask(s, ov, p):
    t, a, t2 = p
    return (s >= t) & ((ov <= a) | (s >= t2))


def _well(key):
    """Training targets of one well: per annotated window (s, overlapped_share, F) of the candidates the metric
    would see (traced, length >= 60, some part inside the zone)."""
    zone = metric._parse_zone(kit.labels(key)["zone"])
    out = []
    for (y, cands), f, (_, F) in zip(kit.candidates(key), kit.features(key), kit.truth_f(key)):
        if F.shape[1] == 0:
            continue
        zc = zone.copy()
        zc[:, 1] = np.maximum(zc[:, 1], y); zc[:, 3] = np.minimum(zc[:, 3], y + kit.WINDOW)
        zc = zc[zc[:, 3] > zc[:, 1]]
        ok = np.zeros(len(cands), bool)
        for i, (e, q, c) in enumerate(cands):
            if c is None or kit.length(c) < 60:
                continue
            parts, part = [], []
            for p in list(c) + [None]:
                if p is None:
                    if len(part) >= 2:
                        parts.append(np.array(part, float))
                    part = []
                else:
                    part.append([p[0], p[1] + y])
            ok[i] = bool(parts) and metric._prepare(parts, zc) is not None
        s = np.array([e * q for e, q, _ in cands])
        out.append((s[ok], f[ok, OV], np.where(F[ok] >= .5, F[ok], 0.)))
    return out


def _proxy(windows, p):
    """Curve-PQ of one well under parameters p, from the candidate-vs-truth F matrices."""
    vals = []
    for s, ov, F in windows:
        P = F[keep_mask(s, ov, p)]
        if not len(P):
            vals.append(0.); continue
        r, c = linear_sum_assignment(-P)
        v = P[r, c]; n = (v > 0).sum()
        vals.append(v.sum() / (n + .5 * (F.shape[1] - n) + .5 * (len(P) - n)))
    return float(np.mean(vals))


def fit(n_jobs=8):
    global PARAMS, FINAL
    from joblib import Parallel, delayed
    data = Parallel(n_jobs=n_jobs)(delayed(_well)(k) for k in kit.WELLS)
    S = np.array(Parallel(n_jobs=n_jobs)(delayed(lambda p: [_proxy(w, p) for w in data])(p) for p in GRID))
    modes = np.array([kit.mode(k) for k in kit.WELLS]); folds = np.array([kit.FOLDS[k] for k in kit.WELLS])
    best = lambda m: GRID[int(np.argmax([kit.mixed(s[m], modes[m]) for s in S]))]
    PARAMS = {k: best(folds != k) for k in range(5)}
    FINAL = best(np.ones(len(folds), bool))
    CACHE.write_text(json.dumps({"folds": {str(k): v for k, v in PARAMS.items()}, "final": FINAL}))
    return PARAMS, FINAL


def select(key, params=None):
    global PARAMS
    if params is None:
        if PARAMS is None:
            if not CACHE.exists():
                fit()
            else:
                PARAMS = {int(k): tuple(v) for k, v in json.loads(CACHE.read_text())["folds"].items()}
        params = PARAMS[kit.FOLDS[key]] if key in kit.FOLDS else FINAL
    out = []
    for (y, cands), f in zip(kit.candidates(key), kit.features(key)):
        s = np.array([e * q for e, q, _ in cands])
        keep = keep_mask(s, f[:, OV], params) if len(cands) else []
        out.append((y, [c for (e, q, c), k in zip(cands, keep) if k and c is not None and kit.length(c) >= 60]))
    return out


if __name__ == "__main__":
    print(fit())
    for key in kit.WELLS:
        kit.write("pred_evidence", key, select(key))
        kit.write("pred_baseline", key, kit.baseline(key))
    new, base = kit.score("pred_evidence"), kit.score("pred_baseline")
    kit.paired(new, base)
    for m in kit.MIX:
        print(m, round(base["Curve-PQ"][base["mode"] == m].mean(), 4), "->", round(new["Curve-PQ"][new["mode"] == m].mean(), 4))
