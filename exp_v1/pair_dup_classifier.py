"""pair-dup-classifier: learned pairwise duplicate classifier + greedy selection (variant v1).
Usage: models = fit_all()  (5 fold models + per-fold threshold, all chosen on the other folds)
       select(key) -> [(y, [curve, ...]), ...]   uses the model/threshold of the folds NOT containing key.
For test time: MODEL, THR = fit_final(kit.WELLS); select(key, model=MODEL, thr=THR)."""
import numpy as np, lightgbm as lgb
from scipy.optimize import linear_sum_assignment
import kit

FI = {n: i for i, n in enumerate(kit.FEATURES)}
UN = ['mask_prob', 'area', 'stability', 'argmax_share', 'overlapped_share', 'ink_prob', 'ink_share', 'owned_share', 'seam_left', 'seam_right']
THRS = np.arange(.20, .61, .02)
_CACHE, MODELS = {}, {}


def raster(curve):
    x = np.full(800, np.nan)
    for p in curve:
        if p is not None:
            r = int(round(p[1] / 2))
            if 0 <= r < 800: x[r] = p[0]
    return x


def window(cands, F, T=None):
    """Pair features of one window. Pair (i, j): i has the lower exists*quality, curves within 4 px on >25% of the shorter."""
    idx = [i for i, (e, q, c) in enumerate(cands) if c is not None and kit.length(c) >= 60]
    n = len(idx)
    e = np.array([cands[i][0] for i in idx]); q = np.array([cands[i][1] for i in idx]); s = e * q
    f = F[idx] if n else np.zeros((0, 12))
    if T is not None: T = T[idx] if n else np.zeros((0, T.shape[1]))
    w = dict(idx=idx, s=s, T=T, pi=np.zeros(0, int), pj=np.zeros(0, int), PX=np.zeros((0, 51), np.float32), lab=np.zeros(0, int))
    if n < 2: return w
    X = np.stack([raster(cands[i][2]) for i in idx]); V = ~np.isnan(X); nv = V.sum(1).astype(float)
    dd = np.abs(X[:, None, :] - X[None, :, :])
    com = (~np.isnan(dd)).sum(2).astype(float)
    w1, w4, w8 = (dd <= 1).sum(2), (dd <= 4).sum(2), (dd <= 8).sum(2)
    near = w4 > 0.25 * np.minimum(nv[:, None], nv[None, :]); ar = np.arange(n)
    ii, jj = np.nonzero(near & ((s[:, None] < s[None, :]) | ((s[:, None] == s[None, :]) & (ar[:, None] > ar[None, :]))))
    if not len(ii): return w
    dp = dd[ii, jj]; c = com[ii, jj]; ci = c.astype(int); r = np.arange(len(ii))
    srt = np.sort(np.where(np.isnan(dp), np.inf, dp), axis=1)
    med = srt[r, ci // 2]; p90 = srt[r, np.minimum((ci * 9) // 10, 799)]
    mx = np.where(np.isnan(dp), -1, dp).max(1); mean = np.nansum(dp, 1) / np.maximum(c, 1)
    smean = np.abs(np.nansum(X[ii] - X[jj], 1)) / np.maximum(c, 1)
    tot = (V[ii] | V[jj]).sum(1).astype(float); a1, a4, a8 = w1[ii, jj], w4[ii, jj], w8[ii, jj]
    tl = f[:, FI['tile_left']]
    cols = [a1 / nv[ii], a4 / nv[ii], a8 / nv[ii], a1 / nv[jj], a4 / nv[jj], a8 / nv[jj], a1 / np.maximum(c, 1), a4 / np.maximum(c, 1),
            c / nv[ii], c / nv[jj], c / tot, a4 / tot, 2 * a4 / (nv[ii] + nv[jj]), mx, med, p90, mean, smean, c - a4, nv[ii], nv[jj],
            s[ii], s[jj], e[ii], e[jj], q[ii], q[jj], s[ii] / s[jj], (tl[ii] == tl[jj]).astype(float), np.abs(tl[ii] - tl[jj]),
            np.full(len(ii), n, float)]
    for u in UN: cols += [f[ii, FI[u]], f[jj, FI[u]]]
    w.update(PX=np.stack(cols, 1).astype(np.float32), pi=ii, pj=jj)
    if T is not None and T.shape[1]:   # label: both candidates match (F>=.5) the same annotated curve
        b = T.argmax(1); g = T.max(1) >= .5
        w['lab'] = (g[ii] & g[jj] & (b[ii] == b[jj])).astype(int)
    else: w['lab'] = np.zeros(len(ii), int)
    return w


def well(key, truth=True):
    k = (key, truth)
    if k not in _CACHE:
        C, F = kit.candidates(key), kit.features(key)
        T = [t for _, t in kit.truth_f(key)] if truth else [None] * len(C)
        _CACHE[k] = [dict(window(c, f, t), y=y, cands=c) for (y, c), f, t in zip(C, F, T)]
    return _CACHE[k]


def greedy(w, p, thr):
    """Repeatedly keep the candidate with the highest score*prod(1-P_dup with kept ones) while it is >= thr."""
    n = len(w['s']); adj = w['s'].astype(float).copy(); keep = []; alive = np.ones(n, bool)
    M = np.zeros((n, n)); M[w['pi'], w['pj']] = p; M[w['pj'], w['pi']] = p
    while alive.any():
        i = int(np.argmax(np.where(alive, adj, -1)))
        if adj[i] < thr: break
        keep.append(i); alive[i] = False; adj = adj * (1 - M[:, i])
    return keep


def fit(keys):
    ws = [w for k in keys for w in well(k) if len(w['pi'])]
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=.05, num_leaves=31, min_child_samples=40, subsample=.8,
                           subsample_freq=1, colsample_bytree=.8, verbose=-1, n_jobs=8)
    return m.fit(np.concatenate([w['PX'] for w in ws]), np.concatenate([w['lab'] for w in ws]))


def pdup(m, w):
    return m.predict_proba(w['PX'])[:, 1] if len(w['pi']) else np.zeros(0)


def _wscore(T, keep):   # tuning proxy built from kit.truth_f (NOT identical to the official metric)
    nt, n = T.shape[1], len(keep)
    if nt + n == 0: return None
    if nt == 0 or n == 0: return 0.
    F = T[keep]; r, c = linear_sum_assignment(-np.where(F >= .5, F, 0)); v = F[r, c]
    return 2 * v[v >= .5].sum() / (nt + n)


def fit_final(keys, folds=None):
    """Model on `keys`; threshold chosen by grouped inner CV inside `keys` (inner out-of-fold P_dup)."""
    folds = folds or kit.FOLDS; inner = {}
    for g in sorted({folds[k] for k in keys}):
        m = fit([k for k in keys if folds[k] != g])
        for k in keys:
            if folds[k] == g: inner[k] = [pdup(m, w) for w in well(k)]
    modes = np.array([kit.mode(k) for k in keys]); best = (-1, .4)
    for t in THRS:
        v = []
        for k in keys:
            x = [_wscore(w['T'], greedy(w, p, t)) for w, p in zip(well(k), inner[k])]; x = [a for a in x if a is not None]
            v.append(np.mean(x) if x else 1.)
        sc = kit.mixed(v, modes)
        if sc > best[0]: best = (sc, float(t))
    return fit(keys), best[1]


def fit_all():
    for f in sorted(set(kit.FOLDS.values())):
        MODELS[f] = fit_final([k for k in kit.WELLS if kit.FOLDS[k] != f])
    return MODELS


def select(key, model=None, thr=None):
    if model is None: model, thr = MODELS[kit.FOLDS[key]]
    out = []
    for w in well(key, truth=False):
        keep = greedy(w, pdup(model, w), thr)
        out.append((w['y'], [w['cands'][w['idx'][i]][2] for i in keep]))
    return out


if __name__ == "__main__":
    fit_all()
    for key in kit.WELLS:
        kit.write("pred_baseline", key, kit.baseline(key)); kit.write("pred_pairdup", key, select(key))
    base = kit.score("pred_baseline"); new = kit.score("pred_pairdup"); kit.paired(new, base)
