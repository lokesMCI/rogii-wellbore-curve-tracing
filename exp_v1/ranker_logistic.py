"""ranker-logistic: regularised logistic correction of exists*quality, thresholded.
P(candidate is a counted pair) = sigmoid(a*logit(exists) + b*logit(quality) + linear terms on mask evidence + length/row-span).
Target: candidate is assigned by the Hungarian matching of ALL candidates of its window to the annotations with F >= 0.5
(kit.truth_f). Candidates that the evaluation zone discards are left out of training (they are neither right nor wrong).
Everything fitted is out-of-fold: for a well of fold f the model is fitted on the other 4 folds and the threshold is
chosen on those 4 folds from inner cross-fitted probabilities (a fast replica of the window metric on the F matrices).
Usage:  python ranker_logistic.py      -> writes pred_ranker/, prints official score and the paired bootstrap.
        select(key)                    -> [(y, [curve, ...]), ...] (out-of-fold for the 336 kit wells)
        fit_final()                    -> (scaler, model, threshold) fitted on all 336 wells for the real test set;
                                          select_with(key, scaler, model, threshold) applies it to any well.
"""
import warnings
from pathlib import Path
import joblib
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import kit
import metric

warnings.filterwarnings("ignore")
C_REG = 0.1                 # fixed a priori grid point (strong-ish L2 on standardised features); not tuned per fold
MIN_LENGTH = 60             # as in kit.baseline
THRESHOLDS = np.round(np.arange(.2, .81, .05), 2)
EVIDENCE = ["mask_prob", "stability", "argmax_share", "overlapped_share", "ink_prob", "ink_share", "owned_share",
            "seam_left", "seam_right"]
NAMES = ["logit_exists", "logit_quality"] + EVIDENCE + ["log_area", "log_length", "row_span", "x_std", "pieces",
                                                        "tile_not_first"]
CACHE = Path(kit.ROOT) / "ranker_cache.pkl"


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def well_features(key):
    """Test-time features: (rows, len(NAMES)) for all candidates of the well in file order, and their lengths."""
    col = {c: j for j, c in enumerate(kit.FEATURES)}
    rows, lengths = [], []
    for (y, cands), f in zip(kit.candidates(key), kit.features(key)):
        for i, (e, q, curve) in enumerate(cands):
            pts = np.array([p for p in (curve or []) if p is not None], float).reshape(-1, 2)
            L = kit.length(curve) if curve is not None else 0.
            span = pts[:, 1].max() - pts[:, 1].min() if len(pts) else 0.
            xs = pts[:, 0].std() if len(pts) else 0.
            pieces = sum(p is None for p in curve) + 1 if curve is not None else 0
            rows.append([_logit(e), _logit(q)] + [f[i, col[c]] for c in EVIDENCE] +
                        [np.log1p(f[i, col["area"]]), np.log1p(L), span / 1600, xs / 100, pieces,
                         float(f[i, col["tile_left"]] > 0)])
            lengths.append(L)
    return np.array(rows, float).reshape(-1, len(NAMES)), np.array(lengths)


def _targets(key):
    """TRAINING ONLY: per candidate (hungarian-counted, scored-by-the-zone), and the per-window F matrices."""
    zone = metric._parse_zone(kit.labels(key)["zone"])
    hung, inzone, Fs, win = [], [], [], []
    for w, ((y, cands), (_, F)) in enumerate(zip(kit.candidates(key), kit.truth_f(key))):
        h = np.zeros(len(cands))
        if F.size:
            r, c = linear_sum_assignment(-F)
            h[r[F[r, c] >= .5]] = 1
        zc = zone.copy()
        zc[:, 1] = np.maximum(zc[:, 1], y)
        zc[:, 3] = np.minimum(zc[:, 3], y + kit.WINDOW)
        zc = zc[zc[:, 3] > zc[:, 1]]
        for e, q, curve in cands:
            ok = False
            if curve is not None and len(zc):
                parts, part = [], []
                for p in list(curve) + [None]:
                    if p is None:
                        if len(part) >= 2:
                            parts.append(np.array(part, float))
                        part = []
                    else:
                        part.append([p[0], p[1] + y])
                ok = bool(parts) and metric._prepare(parts, zc) is not None
            inzone.append(ok)
        hung.extend(h)
        win.extend([w] * len(cands))
        Fs.append(F)
    return np.array(hung), np.array(inzone, bool), np.array(win, int), Fs


def _one(key):
    X, L = well_features(key)
    return (key, X, L) + _targets(key)


def data():
    if CACHE.exists():
        return joblib.load(CACHE)
    out = joblib.Parallel(n_jobs=-1)(joblib.delayed(_one)(k) for k in kit.WELLS)
    joblib.dump(out, CACHE)
    return out


def _well_score(keep, inzone, win, Fs):
    """Replica of the official window metric from the F matrices (agrees with kit.score to ~1e-3)."""
    keep = keep & inzone
    out = []
    for w, F in enumerate(Fs):
        if F.shape[1] == 0:
            continue
        P = F[keep[win == w]]
        if len(P) == 0:
            out.append(0.)
            continue
        r, c = linear_sum_assignment(-P)
        v = P[r, c]
        ok = v >= .5
        n = ok.sum()
        out.append(v[ok].sum() / (n + .5 * (F.shape[1] - n) + .5 * (len(P) - n)))
    return np.mean(out) if out else np.nan


def _fit(D):
    X = np.concatenate([d[1] for d in D])
    y = np.concatenate([d[3] for d in D])
    m = np.concatenate([d[4] for d in D])
    scaler = StandardScaler().fit(X[m])
    model = LogisticRegression(C=C_REG, max_iter=500).fit(scaler.transform(X[m]), y[m])
    return scaler, model


def _prob(d, scaler, model):
    return model.predict_proba(scaler.transform(d[1]))[:, 1] if len(d[1]) else np.zeros(0)


def fit_on(D, folds):
    """Model on wells D (with their fold ids); threshold from probabilities cross-fitted over the folds present in D."""
    folds = np.asarray(folds)
    probs = [None] * len(D)
    for g in np.unique(folds):
        scaler, model = _fit([d for d, f in zip(D, folds) if f != g])
        for i in np.flatnonzero(folds == g):
            probs[i] = _prob(D[i], scaler, model)
    modes = np.array([kit.mode(d[0]) for d in D])

    def value(t):
        v = np.array([_well_score((p >= t) & (d[2] >= MIN_LENGTH), d[4], d[5], d[6]) for d, p in zip(D, probs)])
        ok = ~np.isnan(v)
        return kit.mixed(v[ok], modes[ok])
    threshold = max(THRESHOLDS, key=value)
    return _fit(D) + (threshold,)


_MODELS = {}


def _oof_model(fold):
    if fold not in _MODELS:
        D = [d for d in data() if kit.FOLDS[d[0]] != fold]
        _MODELS[fold] = fit_on(D, [kit.FOLDS[d[0]] for d in D])
    return _MODELS[fold]


def select_with(key, scaler, model, threshold):
    X, L = well_features(key)
    p = model.predict_proba(scaler.transform(X))[:, 1] if len(X) else np.zeros(0)
    out, i = [], 0
    for y, cands in kit.candidates(key):
        kept = []
        for e, q, curve in cands:
            if curve is not None and L[i] >= MIN_LENGTH and p[i] >= threshold:
                kept.append(curve)
            i += 1
        out.append((y, kept))
    return out


def select(key):
    """Out-of-fold selection for a kit well: model and threshold come from the 4 folds not containing the well."""
    return select_with(key, *_oof_model(kit.FOLDS[key]))


def fit_final():
    """For the real test set: fit on all 336 wells, threshold from 5-fold cross-fitted probabilities."""
    D = data()
    return fit_on(D, [kit.FOLDS[d[0]] for d in D])


if __name__ == "__main__":
    for f in range(5):
        scaler, model, t = _oof_model(f)
        print(f"fold {f}: threshold {t}")
    coef = np.array([_MODELS[f][1].coef_[0] for f in range(5)])
    print("standardised coefficients, mean over folds (sd):")
    for n, a, b in sorted(zip(NAMES, coef.mean(0), coef.std(0)), key=lambda t: -abs(t[1])):
        print(f"  {n:18s} {a:+.3f} ({b:.3f})")
    for key in kit.WELLS:
        kit.write("pred_baseline", key, kit.baseline(key))
        kit.write("pred_ranker", key, select(key))
    base = kit.score("pred_baseline")
    new = kit.score("pred_ranker")
    kit.paired(new, base)
