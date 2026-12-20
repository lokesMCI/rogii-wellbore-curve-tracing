"""Well-context ranker for candidate selection (out-of-fold).
A shallow LightGBM scores every candidate from exists/quality, mask evidence, within-window overlap with
higher-scored candidates and well-level context (neighbour windows, x-track recurrence, well counts).
Targets (training only): Hungarian assignment per window that PREFERS the higher exists*quality candidate among
duplicates of one true curve; rows weighted like the metric (mode mix / wells / windows / curves).
Keep a candidate when p >= t; t is tuned on inner out-of-fold predictions of the training folds only.
Usage: python well_context_select.py   (fits, writes pred_wellctx/, prints official score and paired bootstrap)
       from well_context_select import select; select(key)
"""
import itertools, os, pickle, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from joblib import Parallel, delayed
from scipy.optimize import linear_sum_assignment
import kit, metric
warnings.filterwarnings("ignore")
R = kit.WINDOW // 2
CK = os.environ.get("CK", "a60"); DEPTH = int(os.environ.get("DEPTH", 3)); SHIFT = os.environ.get("SHIFT", "0") == "1"
CACHE = str(kit.ROOT / (f"ranker_{CK}.pkl" if DEPTH == 3 else f"ranker_{CK}_d{DEPTH}.pkl"))

def context(df):
    """adds well-context features; uses only candidate-side columns."""
    out = []
    for key, g in df.groupby("key", sort=False):
        g = g.copy(); W = g.W.iloc[0]; n = len(g)
        eq = g["eq"].to_numpy(); ok = (g.valid.to_numpy() > 0) & (g.length.to_numpy() >= 60); conf = ok & (eq >= .4)
        wi = g.wi.to_numpy(); xm = g.xmean.to_numpy(); xmin = g.xmin.to_numpy(); xmax = g.xmax.to_numpy()
        r0 = g.r0.to_numpy(); r1 = g.r1.to_numpy(); xt = g.xtop.to_numpy(); xb = g.xbot.to_numpy()
        nw = wi.max() + 1
        ttop = ok & (r0 <= 10); tbot = ok & (r1 >= R - 11)
        up_eq = np.full(n, np.nan); dn_eq = np.full(n, np.nan); up_d = np.full(n, np.nan); dn_d = np.full(n, np.nan)
        up_n = np.zeros(n); dn_n = np.zeros(n)
        nconf_w = np.bincount(wi[conf], minlength=nw).astype(float)
        seq_w = np.bincount(wi[ok], weights=eq[ok], minlength=nw)
        idx_w = [np.flatnonzero(wi == w) for w in range(nw)]
        for w in range(nw):
            I = idx_w[w]
            for nb, touch_me, touch_nb, xme, xnb, o_eq, o_d, o_n in ((w - 1, ttop, tbot, xt, xb, up_eq, up_d, up_n), (w + 1, tbot, ttop, xb, xt, dn_eq, dn_d, dn_n)):
                if nb < 0 or nb >= nw: continue
                J = idx_w[nb]; J = J[touch_nb[J]]; A = I[touch_me[I]]
                if not len(A): continue
                if not len(J): o_eq[A] = 0; o_d[A] = 100; continue
                D = np.abs(xme[A][:, None] - xnb[J][None, :])
                o_eq[A] = np.where(D <= 8, eq[J][None, :], 0).max(1)
                Dc = np.where(conf[J][None, :], D, 1e9); o_d[A] = np.minimum(Dc.min(1), 100)
                o_n[A] = (D <= 8).sum(1)
        # similar x in other windows
        C = np.flatnonzero(conf)
        sim_m = np.zeros(n); sim_r = np.zeros(n); sim_soft = np.zeros(n); trk_lo = np.zeros(n); trk_hi = np.zeros(n); dens = np.zeros(n)
        if len(C):
            for s in range(0, n, 2000):
                sl = slice(s, s + 2000)
                dm = np.abs(xm[sl, None] - xm[None, C]) <= .02 * W
                dr = (np.abs(xmin[sl, None] - xmin[None, C]) <= .03 * W) & (np.abs(xmax[sl, None] - xmax[None, C]) <= .03 * W)
                other = wi[sl, None] != wi[None, C]
                onehot = np.zeros((len(C), nw)); onehot[np.arange(len(C)), wi[C]] = 1
                sim_m[sl] = (((dm & other) @ onehot) > 0).sum(1)
                sim_r[sl] = (((dr & other) @ onehot) > 0).sum(1)
                trk_lo[sl] = (np.abs(xmin[sl, None] - xmin[None, C]) <= .02 * W).mean(1)
                trk_hi[sl] = (np.abs(xmax[sl, None] - xmax[None, C]) <= .02 * W).mean(1)
                dens[sl] = ((xmin[None, C] <= xm[sl, None]) & (xmax[None, C] >= xm[sl, None]) & other).sum(1)
        den = max(nw - 1, 1)
        g["up_eq"] = up_eq; g["dn_eq"] = dn_eq; g["up_d"] = up_d; g["dn_d"] = dn_d; g["up_n"] = up_n; g["dn_n"] = dn_n
        g["nb_eq_max"] = np.fmax(np.nan_to_num(up_eq, nan=-1), np.nan_to_num(dn_eq, nan=-1))
        g["nb_eq_min"] = np.fmin(np.nan_to_num(up_eq, nan=2), np.nan_to_num(dn_eq, nan=2))
        g["ttop"] = ttop.astype(float); g["tbot"] = tbot.astype(float)
        g["sim_m"] = sim_m / den; g["sim_r"] = sim_r / den; g["trk_lo"] = trk_lo; g["trk_hi"] = trk_hi
        g["dens"] = dens / den
        med = np.median(nconf_w); g["well_med"] = med; g["well_mean"] = nconf_w.mean(); g["well_std"] = nconf_w.std()
        g["win_nconf"] = nconf_w[wi]; g["win_seq"] = seq_w[wi]; g["win_n"] = np.bincount(wi, minlength=nw)[wi]
        g["nconf_rel"] = nconf_w[wi] - med
        pad = np.concatenate([[np.nan], nconf_w, [np.nan]])
        g["nconf_up"] = pad[wi]; g["nconf_dn"] = pad[wi + 2]
        g["rank"] = g.groupby("wi")["eq"].rank(ascending=False, method="first").to_numpy()
        g["rank_rel"] = g["rank"] - med; g["rank_ratio"] = g["rank"] / max(med, 1)
        g["nw"] = nw; g["wpos"] = wi / max(nw - 1, 1); g["last"] = (wi == nw - 1).astype(float); g["first"] = (wi == 0).astype(float)
        g["well_eq_mean"] = eq[ok].mean() if ok.any() else 0
        for c in ("xmean", "xmin", "xmax", "xstd"): g[c + "_r"] = g[c] / W
        g["xrange_r"] = (g.xmax - g.xmin) / W
        mr = np.median((xmax - xmin)[conf]) if conf.any() else 1
        g["xrange_rel"] = (g.xmax - g.xmin) / max(mr, 1)
        g["ok"] = ok.astype(float)
        out.append(g)
    return pd.concat(out, ignore_index=True)
OWN = ["e", "q", "eq"]
MASK = ["mask_prob", "area", "stability", "argmax_share", "overlapped_share", "ink_prob", "ink_share", "owned_share", "seam_left", "seam_right",
        "length", "pieces", "cov", "xstd_r", "xrange_r", "rough", "r0", "r1", "W", "win_n", "win_nconf", "win_seq", "rank",
        "ov_hi", "ov_hi_eq", "ov_any", "ov_cnt", "ov_hi_cnt", "ov_hi_sum", "cover_lo", "xmean_r", "xmin_r", "xmax_r", "modec"]
CTX = ["up_eq", "dn_eq", "up_d", "dn_d", "up_n", "dn_n", "nb_eq_max", "nb_eq_min", "ttop", "tbot", "sim_m", "sim_r", "trk_lo", "trk_hi", "dens",
       "well_med", "well_mean", "well_std", "nconf_rel", "nconf_up", "nconf_dn", "rank_rel", "rank_ratio", "nw", "wpos", "last", "first",
       "well_eq_mean", "xrange_rel"]


def raster(curve):
    x = np.full(R, np.nan)
    if curve is None: return x, 0
    s = np.zeros(R); n = np.zeros(R); pieces = 1
    for p in curve:
        if p is None: pieces += 1; continue
        r = int(p[1]) // 2
        if 0 <= r < R: s[r] += p[0]; n[r] += 1
    ok = n > 0
    x[ok] = s[ok] / n[ok]
    return x, pieces

def cand_features(key):
    cands = kit.candidates(key, CK); feats = kit.features(key, CK)
    W = kit.MODES[key]["width"]; rows = []; XS = []
    for wi, ((y, cs), f) in enumerate(zip(cands, feats)):
        n = len(cs)
        X = np.full((n, R), np.nan)
        eq = np.array([e * q for e, q, _ in cs])
        for i, (e, q, c) in enumerate(cs):
            X[i], pieces = raster(c)
            v = ~np.isnan(X[i]); xs = X[i][v]; idx = np.flatnonzero(v)
            d = dict(key=key, wi=wi, y=y, ci=i, e=e, q=q, eq=e * q, valid=float(c is not None),
                     length=kit.length(c) if c is not None else 0, pieces=pieces, cov=v.mean(),
                     xmean=xs.mean() if len(xs) else -1, xmin=xs.min() if len(xs) else -1, xmax=xs.max() if len(xs) else -1,
                     xstd=xs.std() if len(xs) else 0, r0=idx[0] if len(idx) else -1, r1=idx[-1] if len(idx) else -1,
                     xtop=xs[0] if len(xs) else -1, xbot=xs[-1] if len(xs) else -1,
                     rough=np.abs(np.diff(xs)).mean() if len(xs) > 1 else 0, W=W)
            d.update({k: f[i, j] for j, k in enumerate(kit.FEATURES)})
            rows.append(d)
        # pairwise overlap
        if n:
            V = ~np.isnan(X); Xz = np.nan_to_num(X, nan=-1e9)
            close = (np.abs(Xz[:, None, :] - Xz[None, :, :]) <= 4) & V[:, None, :] & V[None, :, :]
            ov = close.sum(2) / np.maximum(V.sum(1), 1)[:, None]  # share of i's rows near j
            np.fill_diagonal(ov, 0)
            higher = eq[None, :] > eq[:, None]
            for i in range(n):
                d = rows[len(rows) - n + i]
                oh = np.where(higher[i], ov[i], 0)
                d["ov_hi"] = oh.max(); d["ov_hi_eq"] = eq[oh.argmax()] if oh.max() > 0 else 0
                d["ov_any"] = ov[i].max(); d["ov_cnt"] = (ov[i] > .5).sum(); d["ov_hi_cnt"] = (oh > .5).sum()
                d["ov_hi_sum"] = min(oh.sum(), 5)
                lo = np.where(~higher[i], ov[:, i], 0); d["cover_lo"] = lo.max()
    d = pd.DataFrame(rows)
    if len(d): d["modec"] = {"rgb": 0, "bilevel": 1, "palette": 2}[kit.mode(key)]
    return context(d) if len(d) else d



FEATS = OWN + MASK + CTX
T_GRID = np.round(np.arange(.15, .65, .05), 3)


def _train_side(key):
    """TRAINING ONLY: per candidate (label, in_zone, n_true of its window). Uses annotations."""
    zone = metric._parse_zone(kit.labels(key)["zone"]); out = []
    for (y, cs), (_, F) in zip(kit.candidates(key, CK), kit.truth_f(key, CK)):
        n = len(cs); inz = np.zeros(n, bool); lab = np.zeros(n)
        eq = np.array([e * q for e, q, _ in cs]); good = np.zeros(n, bool)
        for i, (e, q, c) in enumerate(cs):
            if c is None: continue
            P = np.array([[p[0], p[1] + y] for p in c if p is not None], float).reshape(-1, 2)
            for x0, y0, x1, y1 in zone:  # the metric clips predictions to the annotated zone
                inz[i] |= bool(((P[:, 0] >= x0) & (P[:, 0] <= x1) & (P[:, 1] >= y0) & (P[:, 1] <= y1)).any())
            good[i] = inz[i] and kit.length(c) >= 60
        if n and F.shape[1]:
            G = np.where((F >= .5) & good[:, None], 1 + .5 * F + eq[:, None], 0)  # prefer the higher-scored duplicate
            r, c = linear_sum_assignment(-G); lab[r[G[r, c] > 0]] = 1
        out.append((lab, inz, np.full(n, F.shape[1]), F))
    return out


def _wscore(F, keep):
    if F.shape[1] == 0: return None
    if not keep.any(): return 0.
    Fm = np.where(F[keep] >= .5, F[keep], 0); r, c = linear_sum_assignment(-Fm)
    return 2 * Fm[r, c].sum() / (F.shape[1] + keep.sum())


def _proxy(D, keep, wells):
    """fast replica of the metric (test-mix) from stored candidate-vs-truth F, used only to tune t on training folds"""
    vals = []
    for k in wells:
        s = [_wscore(F, keep[i] & D["inz"][i]) for i, F in D["win"][k]]
        s = [x for x in s if x is not None]; vals.append(np.mean(s) if s else 0.)
    return kit.mixed(vals, [kit.mode(k) for k in wells])


def _data():
    dfs = Parallel(n_jobs=8)(delayed(cand_features)(k) for k in kit.WELLS)
    tr = Parallel(n_jobs=8)(delayed(_train_side)(k) for k in kit.WELLS)
    df = pd.concat(dfs, ignore_index=True)
    D = dict(win={}); lab, inz, nt = [], [], []; pos = 0
    for k, t in zip(kit.WELLS, tr):
        D["win"][k] = []
        for l, z, n, F in t:
            D["win"][k].append((np.arange(pos, pos + len(l)), F)); pos += len(l); lab.append(l); inz.append(z); nt.append(n)
    assert pos == len(df)
    D["y"] = np.concatenate(lab); D["inz"] = np.concatenate(inz); nt = np.concatenate(nt)
    D["ok"] = df.ok.to_numpy() > 0; D["train"] = D["ok"] & D["inz"] & (nt > 0)
    mode = df.key.map(kit.mode); nwm = pd.Series([kit.mode(k) for k in kit.WELLS]).value_counts()
    nsw = df[nt > 0].groupby("key").wi.nunique()
    w = (mode.map(kit.MIX) / mode.map(nwm) / df.key.map(nsw).fillna(1) / np.maximum(nt, 1)).to_numpy()
    D["w"] = w / w[D["train"]].mean(); D["fold"] = df.key.map(kit.FOLDS).to_numpy(); D["X"] = df[FEATS].to_numpy(float)
    return D


def _fit(D, rows):
    rows = rows & D["train"]
    m = lgb.LGBMClassifier(n_estimators=300, learning_rate=.04, max_depth=DEPTH, num_leaves=8 if DEPTH == 3 else 24, min_child_samples=200, subsample=.7,
                           subsample_freq=1, colsample_bytree=.6, reg_lambda=10, verbose=-1, n_jobs=8, random_state=0)
    return m.fit(D["X"][rows], D["y"][rows], sample_weight=D["w"][rows])


def fit():
    """models[f], thresholds[f] for f in 0..4 use only wells of the other folds; key 'all' is for unseen (test) wells."""
    if os.path.exists(CACHE): return pickle.load(open(CACHE, "rb"))
    D = _data(); fold = D["fold"]; models, ts = {}, {}
    def tune(p, wells):
        return float(T_GRID[int(np.argmax([_proxy(D, D["ok"] & (p >= t), wells) for t in T_GRID]))])
    for f in list(range(5)) + ["all"]:
        tr = fold != f if f != "all" else np.ones(len(fold), bool); inner = np.zeros(len(fold))
        for g in range(5):
            if g != f: inner[fold == g] = _fit(D, tr & (fold != g)).predict_proba(D["X"][fold == g])[:, 1]
        ts[f] = tune(inner, [k for k in kit.WELLS if kit.FOLDS[k] != f])
        models[f] = _fit(D, tr); print("fold", f, "threshold", ts[f], flush=True)
    pickle.dump((models, ts), open(CACHE, "wb")); return models, ts


_STATE = None


def mv(c):
    if not SHIFT: return c
    return [None if p is None else [round(max(p[0] - .25, 0), 2), round(p[1] + .75, 2)] for p in c]


def fpack(windows):
    slots = []
    for y, predictions in windows:
        predictions = sorted(predictions, key=lambda c: next(p[0] for p in c if p is not None))
        for i, curve in enumerate(predictions):
            if len(slots) <= i: slots.append([])
            if slots[i]: slots[i].append(None)
            slots[i].extend(None if p is None else [p[0], round(p[1] + y, 2)] for p in curve)
    return slots


if SHIFT: kit.pack = fpack



def select(key):
    global _STATE
    if _STATE is None: _STATE = fit()
    models, ts = _STATE; f = kit.FOLDS.get(key, "all")
    d = cand_features(key); cands = kit.candidates(key, CK)
    if not len(d): return [(y, []) for y, _ in cands]
    keep = (models[f].predict_proba(d[FEATS].to_numpy(float))[:, 1] >= ts[f]) & (d.ok.to_numpy() > 0)
    out, pos = [], 0
    for y, cs in cands:
        out.append((y, [mv(cs[j][2]) for j in range(len(cs)) if keep[pos + j]])); pos += len(cs)
    return out


if __name__ == "__main__":
    fit()
    for key in kit.WELLS:
        kit.write("pred_wellctx", key, select(key)); kit.write("pred_baseline", key, kit.baseline(key))
    new = kit.score("pred_wellctx"); base = kit.score("pred_baseline")
    print(kit.paired(new, base))
    for m in kit.MIX: print(m, round(base[base["mode"] == m]["Curve-PQ"].mean(), 4), "->", round(new[new["mode"] == m]["Curve-PQ"].mean(), 4))
