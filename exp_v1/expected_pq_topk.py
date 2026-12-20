"""expected-pq-topk: calibrated s_i = E[F if counted else 0] and p_i = P(counted) per candidate (HistGradientBoosting on
exists, quality, 12 mask-evidence features and window context; target = F of the candidate in the Hungarian matching
of ALL window candidates vs annotations, 0 if unmatched or F<0.5), then per window keep the prefix k (sorted by s)
maximising 2*sum(s[:k]) / (alpha*sum(p) + k), k>=1. Everything is fitted out-of-fold with kit.FOLDS; alpha is chosen
on inner cross-fitted predictions of the 4 training folds. Run: python solution.py  (writes pred_topk, scores it)."""
import pickle, sys
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
from scipy.optimize import linear_sum_assignment as lsa
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
import kit, metric

MI = {"rgb": 0, "bilevel": 1, "palette": 2}
ALPHAS = [.6, .7, .8, .9, 1., 1.1, 1.2, 1.35, 1.5]
MIN_LEN = 60


def featurize(key):
    """Test-time inputs only. Per window: (X, length) with X of shape (candidates, 22)."""
    out = []
    for (y, cands), ft in zip(kit.candidates(key), kit.features(key)):
        n = len(cands)
        e = np.array([c[0] for c in cands], float); q = np.array([c[1] for c in cands], float)
        L = np.array([kit.length(c[2]) if c[2] is not None else 0. for c in cands], float)
        s = e * q
        rank = np.argsort(np.argsort(-s))
        X = np.column_stack([e, q, s, L, ft.reshape(n, len(kit.FEATURES)), np.full(n, n), rank, np.full(n, s.sum()),
                             np.full(n, (s >= .4).sum()), np.full(n, MI[kit.mode(key)]),
                             np.full(n, kit.MODES[key]["width"])]) if n else np.zeros((0, 22))
        out.append((X, L))
    return out


def _targets(key):
    """TRAINING ONLY: per window F matrix and whether each candidate survives the zone clipping (in-zone)."""
    zone = metric._parse_zone(kit.labels(key)["zone"])
    out = []
    for (y, cands), (_, F) in zip(kit.candidates(key), kit.truth_f(key)):
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], y); zc[:, 3] = np.minimum(zc[:, 3], y + kit.WINDOW)
        zc = zc[zc[:, 3] > zc[:, 1]]
        inz = []
        for e, q, curve in cands:
            ok = False
            if curve is not None and len(zc):
                parts, part = [], []
                for p in list(curve) + [None]:
                    if p is None:
                        if len(part) >= 2: parts.append(np.array(part, float))
                        part = []
                    else: part.append([int(p[0]), int(p[1]) + y])
                ok = bool(parts) and metric._prepare(parts, zc) is not None
            inz.append(ok)
        out.append((F, np.array(inz, bool)))
    return out


def _wscore(F, keep, inz):
    if F.shape[1] == 0: return None
    keep = keep & inz; k = int(keep.sum())
    if k == 0: return 0.
    Fk = F[keep]; r, c = lsa(-Fk); v = Fk[r, c]; ok = v >= .5; p = ok.sum()
    return v[ok].sum() / (p + .5 * (F.shape[1] - p) + .5 * (k - p))


def cut(s, p, L, alpha):
    """The selection rule: boolean keep mask of one window."""
    n = len(s); keep = np.zeros(n, bool); ok = L >= MIN_LEN
    if not ok.any(): return keep
    s = np.where(ok, s, -1.); o = np.argsort(-s)
    val = 2 * np.cumsum(np.maximum(s[o], 0)) / (alpha * p[ok].sum() + np.arange(1, n + 1)); val[ok.sum():] = -1
    keep[o[:val.argmax() + 1]] = True
    return keep


def _hgb(X, y):
    return HGB(max_iter=200, learning_rate=.06, max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=1.).fit(X, y)


def fit(cache="topk_models.pkl"):
    if Path(cache).exists(): return pickle.load(open(cache, "rb"))
    W = kit.WELLS
    feats = dict(zip(W, Parallel(n_jobs=8)(delayed(featurize)(k) for k in W)))
    targ = dict(zip(W, Parallel(n_jobs=8)(delayed(_targets)(k) for k in W)))
    fold = np.array([kit.FOLDS[k] for k in W]); modes = np.array([kit.mode(k) for k in W])
    X, yB, use, wid, ptr = [], [], [], [], {}
    pos = 0
    for wi, k in enumerate(W):
        for i, ((x, L), (F, inz)) in enumerate(zip(feats[k], targ[k])):
            n = len(x); t = np.zeros(n)
            if n and F.shape[1]:
                r, c = lsa(-F); v = F[r, c]; t[r] = np.where(v >= .5, v, 0)
            X.append(x); yB.append(t); use.append(inz & (F.shape[1] > 0)); wid.append(np.full(n, wi)); ptr[(k, i)] = (pos, pos + n); pos += n
    X, yB, use, wid = np.concatenate(X), np.concatenate(yB), np.concatenate(use), np.concatenate(wid)
    rf = fold[wid]

    def proxy(S, P, alpha, wells):
        v = []
        for k in wells:
            sc = [_wscore(F, cut(S[a:b], P[a:b], L, alpha), inz) for i, ((x, L), (F, inz)) in enumerate(zip(feats[k], targ[k]))
                  for a, b in [ptr[(k, i)]]]
            v.append(np.mean([x for x in sc if x is not None]))
        return kit.mixed(v, [kit.mode(k) for k in wells])

    models = {}
    for f in range(5):
        trf = [g for g in range(5) if g != f]
        S, P = np.zeros(len(X)), np.zeros(len(X))
        for g in trf:   # inner cross-fit, to choose alpha on predictions that are out-of-fold themselves
            tr = np.isin(rf, [h for h in trf if h != g]) & use; te = rf == g
            S[te] = np.clip(_hgb(X[tr], yB[tr]).predict(X[te]), 0, 1); P[te] = np.clip(_hgb(X[tr], yB[tr] > 0).predict(X[te]), 0, 1)
        wells = [k for k in W if kit.FOLDS[k] != f]
        alpha = max(ALPHAS, key=lambda a: proxy(S, P, a, wells))
        tr = np.isin(rf, trf) & use
        models[f] = (_hgb(X[tr], yB[tr]), _hgb(X[tr], yB[tr] > 0), alpha)
        print("fold", f, "alpha", alpha, file=sys.stderr, flush=True)
    pickle.dump(models, open(cache, "wb"))
    return models


MODELS = None


def select(key):
    """Out-of-fold: uses the model whose training folds exclude kit.FOLDS[key]. For test wells use any/all 5 (or refit on all)."""
    global MODELS
    if MODELS is None: MODELS = fit()
    ms, mp, alpha = MODELS[kit.FOLDS[key]]
    out = []
    for (y, cands), (X, L) in zip(kit.candidates(key), featurize(key)):
        if not len(cands): out.append((y, [])); continue
        keep = cut(np.clip(ms.predict(X), 0, 1), np.clip(mp.predict(X), 0, 1), L, alpha)
        out.append((y, [c[2] for c, k in zip(cands, keep) if k]))
    return out


if __name__ == "__main__":
    fit()
    for key in kit.WELLS:
        kit.write("pred_topk", key, select(key))
    new = kit.score("pred_topk"); base = kit.score("pred_baseline", quiet=True)
    print(base.groupby("mode")["Curve-PQ"].mean().round(4).to_dict(), "baseline mix", round(kit.mixed(base["Curve-PQ"], base["mode"]), 4))
    kit.paired(new, base)
