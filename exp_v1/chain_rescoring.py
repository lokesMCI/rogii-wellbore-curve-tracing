"""Chain rescoring (Seq-NMS style) for candidate selection. Imports kit; defines select(key)."""
import itertools, json, pickle, sys
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment
import kit

EDGE = 30          # rows from the window top/bottom in which a curve end counts as touching the boundary
TOLS = [4, 8]
GRID = [dict(tol=t, kind=k, a=a, b=b, thr=th)
        for t in TOLS for k in ("mean", "max") for a in (0, .15, .3, .45, .6, .8) for b in (0, .05, .1, .2)
        for th in (.25, .3, .35, .4, .45, .5, .55) if not (a == 0 and b == 0 and (t != 4 or k != "mean"))]


def ends(curve):
    """(x at window top or nan, x at window bottom or nan)."""
    p = np.array([q for q in curve if q is not None], float)
    top, bot = p[p[:, 1] <= EDGE], p[p[:, 1] >= kit.WINDOW - EDGE]
    return (top[:, 0].mean() if len(top) else np.nan), (bot[:, 0].mean() if len(bot) else np.nan)


def chain_stats(key, tol):
    """Per window: arrays (s, chain_mean, chain_max, chain_len, valid) aligned with kit.candidates(key)."""
    wins = kit.candidates(key)
    S, XT, XB, V = [], [], [], []
    for y, cands in wins:
        s = np.array([e * q for e, q, c in cands], float)
        v = np.array([c is not None and kit.length(c) >= 60 for e, q, c in cands], bool)
        e_ = np.array([ends(c) if ok else (np.nan, np.nan) for (e, q, c), ok in zip(cands, v)], float).reshape(-1, 2)
        S.append(s); V.append(v); XT.append(e_[:, 0]); XB.append(e_[:, 1])
    n = len(wins)
    links = []      # links[w][i, j]: candidate i of window w continues as candidate j of window w+1
    for w in range(n - 1):
        if wins[w + 1][0] - wins[w][0] != kit.WINDOW:
            links.append(np.zeros((len(S[w]), len(S[w + 1])), bool)); continue
        with np.errstate(invalid="ignore"):
            links.append(np.abs(XB[w][:, None] - XT[w + 1][None, :]) <= tol)

    def sweep(order, pred):   # best path (max sum of scores) ending at each candidate: (sum, len, max)
        out = [None] * n
        for w in order:
            s = S[w]
            sm, ln, mx = s.copy(), np.ones(len(s)), s.copy()
            L = pred(w)
            if L is not None and L[0].size:
                ps, pl, pm = out[L[1]]
                cand = np.where(L[0], ps[None, :], -1.)          # (here, previous)
                j = cand.argmax(1); has = cand.max(1) >= 0
                sm = np.where(has, s + ps[j], s); ln = np.where(has, 1 + pl[j], 1.); mx = np.where(has, np.maximum(s, pm[j]), s)
            out[w] = (sm, ln, mx)
        return out
    up = sweep(range(n), lambda w: (links[w - 1].T, w - 1) if w > 0 else None)
    dn = sweep(range(n - 1, -1, -1), lambda w: (links[w], w + 1) if w < n - 1 else None)
    res = []
    for w in range(n):
        sm = up[w][0] + dn[w][0] - S[w]; ln = up[w][1] + dn[w][1] - 1
        res.append((S[w], sm / ln, np.maximum(up[w][2], dn[w][2]), ln, V[w]))
    return res


def new_score(st, cfg):
    s, mean, mx, ln, v = st
    c = mean if cfg["kind"] == "mean" else mx
    return (1 - cfg["a"]) * s + cfg["a"] * c + cfg["b"] * np.minimum(ln - 1, 2) / 2


def select(key, cfg=None):
    cfg = cfg or CONFIG[kit.FOLDS[key] if key in kit.FOLDS else "all"]
    wins = kit.candidates(key)
    out = []
    for (y, cands), st in zip(wins, chain_stats(key, cfg["tol"])):
        keep = (new_score(st, cfg) >= cfg["thr"]) & st[4]
        out.append((y, [c for (e, q, c), k in zip(cands, keep) if k]))
    return out


# ---------------- fitting (annotations as targets only, out-of-fold) ----------------
def proxy_window(F, keep):
    if F.shape[1] == 0:
        return None
    F = F[keep]
    if len(F) == 0:
        return 0.
    r, c = linear_sum_assignment(-F)
    ok = F[r, c] >= .5
    p = ok.sum()
    return F[r, c][ok].sum() / (p + .5 * (F.shape[1] - p) + .5 * (len(F) - p))


def in_zone(key):
    """FITTING ONLY: per window, whether each candidate survives the metric's clipping to the annotated zone
    (candidates outside the zone are ignored by the metric, so the proxy must ignore them too)."""
    import metric
    zone = metric._parse_zone(kit.labels(key)["zone"])
    out = []
    for y, cands in kit.candidates(key):
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], y); zc[:, 3] = np.minimum(zc[:, 3], y + kit.WINDOW)
        zc = zc[zc[:, 3] > zc[:, 1]]
        flags = []
        for e, q, curve in cands:
            parts, part = [], []
            for p in (list(curve) if curve else []) + [None]:
                if p is None:
                    if len(part) >= 2:
                        parts.append(np.array(part, float))
                    part = []
                else:
                    part.append([p[0], p[1] + y])
            flags.append(bool(parts) and len(zc) > 0 and metric._prepare(parts, zc) is not None)
        out.append(np.array(flags, bool))
    return out


def well_task(key):
    T = kit.truth_f(key)
    Z = in_zone(key)
    stats = {t: chain_stats(key, t) for t in TOLS}
    res = np.zeros(len(GRID))
    for g, cfg in enumerate(GRID):
        vals = []
        for (y, F), st, z in zip(T, stats[cfg["tol"]], Z):
            v = proxy_window(F, (new_score(st, cfg) >= cfg["thr"]) & st[4] & z)
            if v is not None:
                vals.append(v)
        res[g] = np.mean(vals) if vals else np.nan
    return res


def fit():
    from joblib import Parallel, delayed
    P = np.array(Parallel(n_jobs=-1)(delayed(well_task)(k) for k in kit.WELLS))   # wells x grid, proxy Curve-PQ
    np.save("proxy.npy", P)
    modes = np.array([kit.mode(k) for k in kit.WELLS]); folds = np.array([kit.FOLDS[k] for k in kit.WELLS])
    ok = ~np.isnan(P).any(1)
    config = {}
    for f in sorted(set(folds)) + ["all"]:
        tr = ok & (folds != f) if f != "all" else ok
        sc = [kit.mixed(P[tr, g], modes[tr]) for g in range(len(GRID))]
        config[str(f)] = dict(GRID[int(np.argmax(sc))], train_proxy=float(max(sc)))
        print(f, config[str(f)], flush=True)
    Path("chain_config.json").write_text(json.dumps(config))
    return config


def load_config():
    p = Path(__file__).parent / "chain_config.json"
    c = json.loads(p.read_text()) if p.exists() else fit()
    return {(int(k) if k != "all" else k): v for k, v in c.items()}


if __name__ == "__main__":
    if "fit" in sys.argv:
        fit()
    CONFIG = load_config()
    for key in kit.WELLS:
        kit.write("pred_chain", key, select(key))
    new = kit.score("pred_chain"); base = kit.score("pred_baseline")
    print(kit.paired(new, base))
else:
    CONFIG = load_config() if (Path(__file__).parent / "chain_config.json").exists() else {}
