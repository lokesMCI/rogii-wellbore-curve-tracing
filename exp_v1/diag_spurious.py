"""diag-spurious: classify the baseline's spurious predictions and missed true curves, per scan mode, and give
the test-mix Curve-PQ that an ORACLE edit of each class alone would reach.  DIAGNOSIS ONLY: every edit uses the
annotations, none of these numbers is an achievable result.  Run next to kit.py:  python diag_spurious.py"""
import json
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.spatial import cKDTree

import kit
import metric

TAU, FMIN = metric.TAU, metric.PAIR_F_MIN
THR, MINLEN = .4, 60
SPUR = ["duplicate", "fragment", "switch", "background", "other"]
MISS = ["coincident", "subthreshold", "fragments", "partial", "nothing"]


def select(key):
    """The variant analysed here is the production rule itself."""
    return kit.baseline(key, THR, MINLEN)


def prf(P, G):
    """precision, recall, F (not thresholded) of prepared curves P against G: arrays (len(P), len(G))."""
    n_p, n_g = len(P), len(G)
    if not n_p or not n_g:
        z = np.zeros((n_p, n_g))
        return z, z.copy(), z.copy()
    gl, pl = np.array([len(c.pts) for c in G]), np.array([len(c.pts) for c in P])
    tg, tp = cKDTree(np.concatenate([c.pts for c in G])), cKDTree(np.concatenate([c.pts for c in P]))
    g_of, p_of = np.repeat(np.arange(n_g), gl), np.repeat(np.arange(n_p), pl)
    m = tp.sparse_distance_matrix(tg, TAU + 1e-9, output_type="ndarray")
    i, j = m["i"], m["j"]
    u = np.unique(i * n_g + g_of[j])
    prec = np.bincount(p_of[u // n_g] * n_g + u % n_g, minlength=n_p * n_g).reshape(n_p, n_g) / pl[:, None]
    u = np.unique(j * n_p + p_of[i])
    rec = np.bincount(g_of[u // n_p] * n_p + u % n_p, minlength=n_p * n_g).reshape(n_g, n_p).T / gl[None, :]
    tot = prec + rec
    return prec, rec, np.where(tot > 0, 2 * prec * rec / np.where(tot > 0, tot, 1.), 0.)


def assign(F, n_g):
    """official window score of prediction rows F (thresholded here); returns (value, row->col of counted pairs)."""
    if not len(F):
        return 0., {}
    F = np.where(F >= FMIN, F, 0.)
    value, pairs, _, _ = metric._assign(F, n_g, len(F))
    from scipy.optimize import linear_sum_assignment
    r, c = linear_sum_assignment(-F)
    return value, {a: b for a, b in zip(r, c) if F[a, b] >= FMIN}


def prepare(curve, y, zc):
    parts, part = [], []
    for p in list(curve) + [None]:
        if p is None:
            if len(part) >= 2:
                parts.append(np.array(part, float))
            part = []
        else:
            part.append([p[0], p[1] + y])
    return metric._prepare(parts, zc) if parts else None


def well(key):
    row = kit.labels(key)
    zone = metric._parse_zone(row["zone"])
    truth = metric._Parts(metric._parse_curves(row["curves"], ValueError, key))
    feats = kit.features(key)
    scores, counts, rows = defaultdict(list), Counter(), []
    for (y, cands), feat in zip(kit.candidates(key), feats):
        zc = zone.copy()
        zc[:, 1] = np.maximum(zc[:, 1], y)
        zc[:, 3] = np.minimum(zc[:, 3], y + kit.WINDOW)
        zc = zc[zc[:, 3] > zc[:, 1]]
        G = truth.window(zc) if len(zc) else []
        if not G:
            continue
        n_g = len(G)
        C, s, keep, tile = [], [], [], []
        for (e, q, curve), f in zip(cands, feat):
            if curve is None:
                continue
            c = prepare(curve, y, zc)
            if c is None:
                continue
            C.append(c); s.append(e * q); tile.append(f[9])
            keep.append(e * q >= THR and kit.length(curve) >= MINLEN)
        s, keep, tile = np.array(s), np.array(keep, bool), np.array(tile)
        P, R, F = prf(C, G)
        K = np.flatnonzero(keep)
        base, pair = assign(F[K], n_g)
        pair = {K[a]: b for a, b in pair.items()}             # candidate -> truth
        won = {b: a for a, b in pair.items()}                 # truth -> candidate
        counts["windows"] += 1; counts["true"] += n_g; counts["kept"] += len(K); counts["paired"] += len(pair)
        counts["sumF"] += sum(F[a, b] for a, b in pair.items())
        # ---- spurious
        scls = {}
        for i in K:
            if i in pair:
                continue
            f = F[i]
            if f.max() >= FMIN:
                cls = "duplicate"
                j = int(f.argmax())
                counts["dup:seam" if j in won and tile[won[j]] != tile[i] else "dup:same_tile"] += 1
                counts["dup:beats_winner_F"] += j in won and f[j] > F[won[j], j]
            elif P[i].max() >= .8:
                cls = "fragment"
            elif ((f >= .3) & (f < FMIN)).sum() >= 2:
                cls = "switch"
            elif f.max() < .2:
                cls = "background"
                counts["bg:P_union<.2"] += P[i].sum() < .2
            else:
                cls = "other"
            scls[i] = cls
            rows.append(("spur", cls, s[i], f.max(), P[i].max(), len(C[i].pts)))
        # ---- missed
        mcls, extra = {}, {}
        for j in range(n_g):
            if j in won:
                continue
            f = F[:, j] if len(C) else np.zeros(0)
            if len(f) and f[keep].max(initial=0) >= FMIN:
                cls = "coincident"
            elif len(f) and f.max() >= FMIN:
                cls = "subthreshold"
            elif len(f) and (P[:, j] >= .8).any():
                cls = "fragments"
                members = np.flatnonzero(P[:, j] >= .8)
                union = metric._Curve(np.concatenate([C[i].pts for i in members]))
                up, ur, uf = prf([union], G)
                extra[j] = (members, uf[0])
                counts["frag:union_F>=.5"] += uf[0, j] >= FMIN
            elif len(f) and f.max() >= .2:
                cls = "partial"
            else:
                cls = "nothing"
            mcls[j] = cls
            rows.append(("miss", cls, s[int(f.argmax())] if len(f) else 0., f.max(initial=0),
                         P[:, j].max(initial=0) if len(f) else 0., len(G[j].pts)))
        for c in scls.values():
            counts["spur:" + c] += 1
        for c in mcls.values():
            counts["miss:" + c] += 1

        def sc(idx, virtual=()):
            M = F[list(idx)] if len(idx) else np.zeros((0, n_g))
            if len(virtual):
                M = np.vstack([M] + [v[None] for v in virtual])
            return assign(M, n_g)[0]

        def one(j, value):
            v = np.zeros(n_g); v[j] = value
            return v

        scores["baseline"].append(base)
        for c in SPUR:
            scores["drop " + c].append(sc([i for i in K if scls.get(i) != c]))
        scores["drop ALL spurious"].append(sc([i for i in K if i in pair]))
        best = lambda j, mask: int(np.flatnonzero(mask)[F[mask, j].argmax()])
        # coincident: emit the kept candidate that also fits the missed truth a second time
        co = [F[best(j, keep)] for j, c in mcls.items() if c == "coincident"]
        scores["fix coincident (emit kept curve twice)"].append(sc(K, co))
        su = sorted({best(j, ~keep) for j, c in mcls.items() if c == "subthreshold"})
        scores["fix subthreshold (add best low-score cand)"].append(sc(list(K) + su))
        drop = {i for j, (mem, uf) in extra.items() if uf[j] >= FMIN for i in mem}
        un = [uf for j, (mem, uf) in extra.items() if uf[j] >= FMIN]
        scores["fix fragments (merge all P>=.8 pieces)"].append(sc([i for i in K if i not in drop], un))
        for c in MISS:
            scores[f"ideal {c} (missed -> F=1)"].append(sc(K, [one(j, 1.) for j, k in mcls.items() if k == c]))
        scores["ideal ALL missed (F=1)"].append(sc(K, [one(j, 1.) for j in mcls]))
        scores["fix coincident+subthreshold+merge"].append(sc([i for i in list(K) + su if i not in drop], co + un))
        scores["drop ALL spurious + coinc+subthr+merge"].append(
            sc([i for i in list(K) + su if i not in drop and (i in pair or i in su)], co + un))
        scores["no spurious, no missed, same F (localisation only)"].append(
            sc([i for i in K if i in pair], [one(j, 1.) for j in mcls]))
        # reference oracle: best selection among dumped candidates = Hungarian on all, keep counted pairs
        _, allpair = assign(F, n_g)
        scores["oracle select among all cands (1 per truth)"].append(sc(sorted(allpair)))
    return key, {k: float(np.mean(v)) for k, v in scores.items()}, counts, rows


if __name__ == "__main__":
    out = Parallel(n_jobs=8)(delayed(well)(k) for k in kit.WELLS)
    modes = np.array([kit.mode(k) for k, *_ in out])
    S = pd.DataFrame([o[1] for o in out], index=[o[0] for o in out])
    # check the local scorer against the official one
    for key in kit.WELLS:
        kit.write("pred_baseline", key, select(key))
    official = kit.score("pred_baseline", quiet=True)
    print("official baseline test-mix %.4f | local %.4f | max |per-well diff| %.2e" % (
        kit.mixed(official["Curve-PQ"], official["mode"]), kit.mixed(S["baseline"], modes),
        np.abs(official["Curve-PQ"].to_numpy() - S["baseline"].to_numpy()).max()))
    # counts
    C = pd.DataFrame([o[2] for o in out]).fillna(0)
    C["mode"] = modes
    T = C.groupby("mode").sum().T
    T["all"] = T.sum(axis=1)
    pd.set_option("display.width", 200)
    print("\nCOUNTS (raw, over scored windows)\n", T.round(1).to_string())
    per = T / T.loc["windows"]
    print("\nPER WINDOW\n", per.loc[[i for i in T.index if i[:4] in ("spur", "miss") or i in ("true", "kept", "paired")]].round(3).to_string())
    print("\nmean F of counted pairs\n", (T.loc["sumF"] / T.loc["paired"]).round(4).to_string())
    # oracle edits
    res = []
    for col in S.columns:
        r = {"edit": col, "mix": kit.mixed(S[col], modes), "delta": kit.mixed(S[col] - S["baseline"], modes)}
        for m in kit.MIX:
            r[m] = S[col][modes == m].mean()
        res.append(r)
    R_ = pd.DataFrame(res).set_index("edit")
    print("\nORACLE EDITS (uses labels: diagnosis, not a result)\n", R_.round(4).to_string())
    D = pd.DataFrame([r for o in out for r in o[3]], columns=["kind", "cls", "score", "bestF", "bestP", "npts"])
    print("\nmedians per class (score = exists*quality of the candidate / of the best-F candidate for a missed truth)\n",
          D.groupby(["kind", "cls"]).agg(n=("score", "size"), score=("score", "median"), bestF=("bestF", "median"),
                                         bestP=("bestP", "median"), npts=("npts", "median")).round(3).to_string())
    json.dump({"counts": T.to_dict(), "edits": R_.to_dict()}, open("diag_spurious.json", "w"), indent=1)
