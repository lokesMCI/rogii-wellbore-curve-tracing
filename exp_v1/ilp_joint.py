"""ilp-joint: per-window joint set selection.  maximise  sum_i (u_i - lam)  -  beta * sum_{i<j} d_ij * min(u_i, u_j)
u_i  = expected matched F of candidate i (HistGB regressor on scores + mask evidence; target = F it gets in the
       oracle Hungarian assignment of its window, 0 if unassigned)
d_ij = probability that i and j are duplicates (both F>=.5 on the same annotated curve; HistGB classifier on
       asymmetric containment, median x-distance, overlapped_share, seam features)
Everything is fitted out-of-fold (kit.FOLDS); (lam, beta) for fold k are tuned on the other 4 folds using inner
out-of-fold predictions (models that saw neither fold k nor the fold being predicted).
Usage: python ilp_joint.py   -> builds cache, fits, writes pred_ilp/, scores.   select(key) is the predictor."""
import pickle, sys, itertools
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
from scipy.optimize import linear_sum_assignment as lsa
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
import kit, metric

HERE = Path(kit.ROOT)
MODEC = {"rgb": 0, "bilevel": 1, "palette": 2}
LAMS = [.30, .34, .38, .42, .46, .50]
BETAS = [0., .25, .5, .75, 1., 1.5]

# ---------------------------------------------------------------- geometry (test-time inputs only)
def _rows(curve):
    a = np.full(801, np.nan)
    if curve is not None:
        for p in curve:
            if p is not None:
                k = int(round(p[1] / 2))
                if 0 <= k <= 800: a[k] = p[0]
    return a

def geom(key):
    out = []
    for (y, cands), fe in zip(kit.candidates(key), kit.features(key)):
        n = len(cands)
        X = np.array([_rows(c) for e, q, c in cands]).reshape(n, 801)
        valid = ~np.isnan(X); npts = valid.sum(1)
        cont = np.zeros((n, n)); md = np.full((n, n), 999.)
        for i in range(n):
            d = np.abs(X - X[i])
            cont[i] = (d <= 4).sum(1) / max(npts[i], 1)      # share of i's rows within 4 px of j
            both = valid & valid[i]
            for j in np.flatnonzero(both.sum(1) > 0):
                md[i, j] = np.median(d[j][both[j]])
        out.append(dict(y=y, e=np.array([c[0] for c in cands], float), q=np.array([c[1] for c in cands], float),
                        ok=np.array([c[2] is not None and kit.length(c[2]) >= 60 for c in cands], bool),
                        len=np.array([kit.length(c[2]) if c[2] is not None else 0 for c in cands]),
                        feat=fe.reshape(n, len(kit.FEATURES)), cont=cont, md=md, npts=npts))
    return out

# ---------------------------------------------------------------- training targets (labels; never features)
def targets(key):
    row = kit.labels(key); zone = metric._parse_zone(row["zone"]); out = []
    for (y, cands), (y2, F) in zip(kit.candidates(key), kit.truth_f(key)):
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], y); zc[:, 3] = np.minimum(zc[:, 3], y + 1600); zc = zc[zc[:, 3] > zc[:, 1]]
        inz = []
        for e, q, curve in cands:   # does the metric count this candidate at all (anything left inside the zone)?
            ok = False
            if curve is not None and len(zc):
                parts, part = [], []
                for p in list(curve) + [None]:
                    if p is None:
                        if len(part) >= 2: parts.append(np.array(part, float))
                        part = []
                    else: part.append([p[0], p[1] + y])
                ok = bool(parts) and metric._prepare(parts, zc) is not None
            inz.append(ok)
        out.append(dict(F=np.where(F >= .5, F, 0.), inz=np.array(inz, bool)))
    return out

def _one(key):
    g, t = geom(key), targets(key)
    for a, b in zip(g, t): a.update(b)
    return key, g

def cache():
    p = HERE / "ilp_cache.pkl"
    if not p.exists():
        pickle.dump(dict(Parallel(n_jobs=8)(delayed(_one)(k) for k in kit.WELLS)), p.open("wb"))
    return pickle.load(p.open("rb"))

# ---------------------------------------------------------------- features
def ufeat(w, key):
    s = w["e"] * w["q"]; n = len(s)
    return np.column_stack([w["e"], w["q"], s, w["feat"], w["len"], w["npts"], np.full(n, MODEC[kit.mode(key)]),
                            np.full(n, kit.MODES[key]["width"])]).reshape(n, 19)

def pairs(w):
    """candidate pairs (hi, lo) by exists*quality that overlap geometrically, with features"""
    s = w["e"] * w["q"]; C = w["cont"]; f = w["feat"]
    I, J = np.nonzero((np.maximum(C, C.T) >= .2) & w["ok"][:, None] & w["ok"][None, :])
    m = (s[I] > s[J]) | ((s[I] == s[J]) & (I < J)); I, J = I[m], J[m]
    X = np.column_stack([C[I, J], C[J, I], np.minimum(w["md"][I, J], 999), s[I], s[J], f[J, 4], f[J, 3], f[I, 3],
                         f[I, 10], f[I, 11], f[J, 10], f[J, 11], f[I, 9] == f[J, 9], f[I, 7], f[J, 7],
                         w["len"][J] / np.maximum(w["len"][I], 1), w["npts"][I], w["npts"][J]]).reshape(len(I), 18)
    return I, J, X

def utarget(w):
    F = w["F"]; t = np.zeros(len(w["e"])); use = w["ok"] & w["inz"]
    idx = np.flatnonzero(use)
    if F.shape[1] and len(idx):
        r, c = lsa(-F[idx]); t[idx[r]] = F[idx[r], c]
    return t, use & (F.shape[1] > 0)

def dtarget(w, I, J):
    F = w["F"]
    if F.shape[1] == 0: return np.zeros(len(I)), np.zeros(len(I), bool)
    a = F.argmax(1); mx = F.max(1)
    return ((a[I] == a[J]) & (mx[I] > 0) & (mx[J] > 0)).astype(float), w["inz"][I] & w["inz"][J]

def fit(D, keys):
    Xu, yu, Xd, yd = [], [], [], []
    for k in keys:
        for w in D[k]:
            t, use = utarget(w); Xu.append(ufeat(w, k)[use]); yu.append(t[use])
            I, J, X = pairs(w); t, use = dtarget(w, I, J); Xd.append(X[use]); yd.append(t[use])
    mu = HistGradientBoostingRegressor(max_iter=200, learning_rate=.05, max_leaf_nodes=15, min_samples_leaf=100, random_state=0)
    mu.fit(np.concatenate(Xu), np.concatenate(yu))
    md = HistGradientBoostingClassifier(max_iter=200, learning_rate=.05, max_leaf_nodes=15, min_samples_leaf=100, random_state=0)
    md.fit(np.concatenate(Xd), np.concatenate(yd))
    return mu, md

def predict(models, D, keys):
    """-> {key: [(u, I, J, d), ...]}"""
    mu, md = models; out = {}
    for k in keys:
        ws = D[k] if D is not None else geom(k)
        U = mu.predict(np.concatenate([ufeat(w, k) for w in ws])) if sum(len(w["e"]) for w in ws) else np.zeros(0)
        P = [pairs(w) for w in ws]
        Xd = np.concatenate([p[2] for p in P]) if P else np.zeros((0, 18))
        dd = md.predict_proba(Xd)[:, 1] if len(Xd) else np.zeros(0)
        res, a, b = [], 0, 0
        for w, (I, J, X) in zip(ws, P):
            n = len(w["e"]); u = np.where(w["ok"], U[a:a + n], -1.); a += n
            res.append((u, I, J, dd[b:b + len(I)])); b += len(I)
        out[k] = res
    return out

# ---------------------------------------------------------------- the joint selection
def solve(u, I, J, d, lam, beta):
    """maximise sum(u_i - lam) - beta*sum_pairs d_ij*min(u_i,u_j): greedy by u, then 1-flip local search"""
    n = len(u); sel = np.zeros(n, bool)
    if n == 0: return sel
    if beta == 0 or len(I) == 0: return u > lam
    C = np.zeros((n, n)); c = beta * d * np.minimum(u[I], u[J]).clip(0); C[I, J] = c; C[J, I] = c
    gain = u - lam
    for i in np.argsort(-u):
        if gain[i] - C[i, sel].sum() > 0: sel[i] = True
    for _ in range(3 * n):
        m = gain - C[:, sel].sum(1)            # marginal value of each item given the current set
        flip = np.where(sel, -m, m); i = flip.argmax()
        if flip[i] <= 1e-9: break
        sel[i] = ~sel[i]
    return sel

def wscore(w, sel):
    F = w["F"][sel & w["inz"]]
    if F.shape[0] == 0: return 0.
    r, c = lsa(-F); v = F[r, c]; p = (v > 0).sum()
    return v.sum() / (p + .5 * (F.shape[1] - p) + .5 * (F.shape[0] - p))

def proxy(D, pred, keys, lam, beta):
    """per-well proxy of the official metric (agrees with kit.score to ~1e-3)"""
    out = []
    for k in keys:
        s = [wscore(w, solve(*p, lam, beta)) for w, p in zip(D[k], pred[k]) if w["F"].shape[1]]
        out.append(np.mean(s) if s else np.nan)
    return np.array(out)

def _grid(D, pred, keys):
    return {(l, b): proxy(D, pred, keys, l, b) for l in LAMS for b in BETAS}

def fit_all():
    """nested out-of-fold fit: models[f] is trained without fold f; params[f] tuned on the other folds"""
    p = HERE / "ilp_fit.pkl"
    if p.exists(): return pickle.load(p.open("rb"))
    D = cache(); F = range(5); by = {f: [k for k in kit.WELLS if kit.FOLDS[k] == f] for f in F}
    def inner(f, j):       # model without folds f and j, predicting j, then the whole (lam, beta) grid on j
        m = fit(D, [k for k in kit.WELLS if kit.FOLDS[k] not in (f, j)])
        return f, j, _grid(D, predict(m, D, by[j]), by[j])
    res = Parallel(n_jobs=8)(delayed(inner)(f, j) for f in F for j in F if j < f) # (f,j) and (j,f) share the model
    grids = {}
    for f, j, g in res: grids[(f, j)] = (g, by[j])
    D2 = D
    def inner2(f, j):
        m = fit(D2, [k for k in kit.WELLS if kit.FOLDS[k] not in (f, j)])
        return f, j, _grid(D2, predict(m, D2, by[f]), by[f])
    for f, j, g in Parallel(n_jobs=8)(delayed(inner2)(f, j) for f in F for j in F if j < f): grids[(j, f)] = (g, by[f])
    models = dict(Parallel(n_jobs=5)(delayed(lambda f: (f, fit(D, [k for k in kit.WELLS if kit.FOLDS[k] != f])))(f) for f in F))
    params, thr = {}, {}
    for f in F:
        best = {}
        for key in itertools.product(LAMS, BETAS):
            v = np.concatenate([grids[(f, j)][0][key] for j in F if j != f])
            ks = sum([grids[(f, j)][1] for j in F if j != f], [])
            ok = ~np.isnan(v); best[key] = kit.mixed(v[ok], np.array([kit.mode(k) for k in ks])[ok])
        params[f] = max(best, key=best.get)
        thr[f] = max((k for k in best if k[1] == 0), key=best.get)     # ablation: calibrated threshold only
        print("fold", f, "joint", params[f], round(best[params[f]], 4), "| threshold-only", thr[f], round(best[thr[f]], 4), flush=True)
    out = dict(models=models, params=params, thr=thr)
    pickle.dump(out, p.open("wb"))
    return out

_FIT = None
def select(key, joint=True):
    global _FIT
    if _FIT is None: _FIT = fit_all()
    f = kit.FOLDS[key]          # on real test wells: use any one model/params (or average the 5 models)
    lam, beta = _FIT["params" if joint else "thr"][f]
    ws = geom(key); pred = predict(_FIT["models"][f], {key: ws}, [key])[key]
    cands = kit.candidates(key); out = []
    for (y, cs), p in zip(cands, pred):
        sel = solve(*p, lam, beta)
        out.append((y, [c[2] for c, s in zip(cs, sel) if s and c[2] is not None]))
    return out

def _write(key, d, joint):
    kit.write(d, key, select(key, joint))

if __name__ == "__main__":
    fit_all()
    for d, joint in (("pred_ilp", True), ("pred_thr", False)):
        Parallel(n_jobs=8)(delayed(_write)(k, d, joint) for k in kit.WELLS)
    base = kit.score("pred_baseline")
    for d in ("pred_thr", "pred_ilp"):
        print("==", d); new = kit.score(d); kit.paired(new, base)
