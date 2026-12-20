"""Set-head candidate rescoring for Curve-PQ selection (CPU, ~10 min for the full 5-fold run).

Per window, every candidate gets a predicted matched-F from the mean of two small heads (3 seeds each):
  A) 1-layer self-attention over the candidates of the window (d=48, dropout .3, 8 epochs)
  B) the same network without attention (per-candidate MLP, d=96, 15 epochs)
Inputs per candidate: 65-d query embedding, exists, quality, their product and logits, 12 mask-evidence features,
8 polyline geometry numbers. Target: the F of the candidate in the Hungarian matching of its window (0 if unmatched
or F < .5). Candidates outside the evaluation zone and windows without annotated curves are ignored by the metric,
so they get no loss (they stay in the set as context). Keep a candidate when prediction >= threshold.
Everything is out-of-fold: the heads for fold f are trained on the other four folds, and the threshold used on
fold f is the one maximising the metric of the out-of-fold predictions of the other four folds.

  python sethead_final.py     -> builds the cache, runs the CV, writes pred_sethead/, scores against kit.baseline
  select(key)                 -> [(y, [curve, ...]), ...] like kit.baseline (uses the fold models of the well's fold;
                                 for a well outside kit.FOLDS: all fold models averaged, mean of the fold thresholds)
"""
import pickle
import numpy as np
import torch
import torch.nn as nn
from joblib import Parallel, delayed
from scipy.optimize import linear_sum_assignment

import kit
import metric

CACHE_FILE, MODEL_FILE = kit.ROOT / "sethead_cache.pkl", kit.ROOT / "sethead_models.pkl"
CONFIGS = [dict(attn=True, d=48, drop=.3, epochs=8), dict(attn=False, d=96, drop=.1, epochs=15)]
SEEDS = (0, 1, 2)
THRESHOLDS = np.round(np.arange(.20, .701, .02), 2)


# ---------------------------------------------------------------- inputs (no labels) and targets (labels)
def geometry(c):
    pts = np.array([p for p in c if p is not None], float) if c is not None else np.zeros((0, 2))
    if len(pts) < 2:
        return [0.] * 8
    x, y = pts[:, 0], pts[:, 1]
    return [x.mean(), x.min(), x.max(), x.std(), y.min() / 1600, y.max() / 1600, len(pts) * 2 / 1600, kit.length(c) / 1600]


def well_inputs(key):
    """Test-time information only: one dict per window."""
    out = []
    for (y, cands), feat, emb in zip(kit.candidates(key), kit.features(key), kit.embeddings(key)):
        out.append(dict(y=y, ex=np.array([c[0] for c in cands], float), q=np.array([c[1] for c in cands], float), feat=feat,
                        emb=np.asarray(emb, np.float32).reshape(len(cands), -1),
                        geom=np.array([geometry(c[2]) for c in cands], float).reshape(-1, 8),
                        valid=np.array([c[2] is not None and kit.length(c[2]) >= 60 for c in cands], bool),
                        width=kit.MODES[key]["width"]))
    return out


def well_labels(key, windows):
    """TRAINING ONLY: adds F (candidates x annotated curves) and inzone (the metric counts the candidate)."""
    zone = metric._parse_zone(kit.labels(key)["zone"])
    for w, (y, cands), (y2, F) in zip(windows, kit.candidates(key), kit.truth_f(key)):
        zc = zone.copy(); zc[:, 1] = np.maximum(zc[:, 1], y); zc[:, 3] = np.minimum(zc[:, 3], y + kit.WINDOW)
        zc = zc[zc[:, 3] > zc[:, 1]]
        flags = []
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
            flags.append(ok)
        w["F"], w["inzone"] = F, np.array(flags, bool)
    return key, windows


def load_cache():
    if not CACHE_FILE.exists():
        pickle.dump(dict(Parallel(n_jobs=8)(delayed(lambda k: well_labels(k, well_inputs(k)))(k) for k in kit.WELLS)), open(CACHE_FILE, "wb"))
    return pickle.load(open(CACHE_FILE, "rb"))


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def inputs(w):
    f, g, W = w["feat"].copy(), w["geom"].copy(), max(w["width"], 1)
    f[:, 1] = np.log1p(f[:, 1]); f[:, 8] /= 64; f[:, 9] /= W
    g[:, :4] /= W
    s = np.stack([w["ex"], w["q"], w["ex"] * w["q"], logit(w["ex"]), logit(w["q"]), w["valid"].astype(float)], 1)
    return np.concatenate([w["emb"], s, f, g], 1).astype(np.float32)


def target(w):
    F = w["F"] * (w["valid"] & w["inzone"])[:, None]
    t = np.zeros(len(F), np.float32)
    if F.size:
        r, c = linear_sum_assignment(-F)
        t[r] = np.where(F[r, c] >= .5, F[r, c], 0.)
    t[~w["inzone"]] = -1                      # ignored by the metric -> no loss
    return t


# ---------------------------------------------------------------- fast copy of the metric for threshold tuning
def window_score(w, keep):
    F = w["F"][keep & w["inzone"]]
    if F.shape[1] == 0:
        return None                           # the metric skips windows without annotated curves
    if not F.size:
        return 0.
    r, c = linear_sum_assignment(-F); v = F[r, c]
    return 2 * v[v >= .5].sum() / (F.shape[0] + F.shape[1])


def proxy(cache, keys, P, t):
    values, modes = [], []
    for k in keys:
        s = [window_score(w, (p >= t) & w["valid"]) for w, p in zip(cache[k], P[k])]
        s = [x for x in s if x is not None]
        if s:
            values.append(np.mean(s)); modes.append(kit.mode(k))
    return kit.mixed(values, modes)


# ---------------------------------------------------------------- model
class SetHead(nn.Module):
    def __init__(self, d_in, d, drop, attn):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d_in, d), nn.GELU(), nn.Linear(d, d))
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=drop, batch_first=True, norm_first=True), 1) if attn else None
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))

    def forward(self, x, pad):
        h = self.inp(x)
        if self.enc is not None:
            h = self.enc(h, src_key_padding_mask=pad)
        return self.out(h).squeeze(-1)


def batchify(X, T, idx):
    n = max(len(X[i]) for i in idx)
    x = torch.zeros(len(idx), n, X[0].shape[1]); t = -torch.ones(len(idx), n); pad = torch.ones(len(idx), n, dtype=torch.bool)
    for b, i in enumerate(idx):
        k = len(X[i]); x[b, :k] = torch.from_numpy(X[i]); pad[b, :k] = False
        if T is not None:
            t[b, :k] = torch.from_numpy(T[i])
    return x, t, pad


def fit(cache, train_keys, seed, attn, d, drop, epochs):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    W = [w for k in train_keys for w in cache[k] if len(w["ex"]) and w["F"].shape[1]]
    X, T = [inputs(w) for w in W], [target(w) for w in W]
    A = np.concatenate(X); mu, sd = A.mean(0), A.std(0) + 1e-6
    X = [(x - mu) / sd for x in X]
    model = SetHead(X[0].shape[1], d, drop, attn)
    order = np.argsort([len(x) for x in X])
    chunks = [order[i:i + 64] for i in range(0, len(order), 64)]
    opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epochs * len(chunks), pct_start=.1)
    model.train()
    for _ in range(epochs):
        for ci in rng.permutation(len(chunks)):
            x, t, pad = batchify(X, T, chunks[ci])
            m = ~pad & (t >= 0)
            loss = nn.functional.binary_cross_entropy_with_logits(model(x, pad)[m], t[m])
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.); opt.step(); sched.step()
    return model.eval(), mu, sd


@torch.no_grad()
def predict(fitted, windows):
    ps = [np.zeros(len(w["ex"]), np.float32) for w in windows]
    idx = [i for i, w in enumerate(windows) if len(w["ex"])]
    for model, mu, sd in fitted if idx else []:
        X = [(inputs(windows[i]) - mu) / sd for i in idx]
        x, _, pad = batchify(X, None, list(range(len(X))))
        p = torch.sigmoid(model(x, pad)).numpy()
        for b, i in enumerate(idx):
            ps[i] += p[b, :len(ps[i])] / len(fitted)
    return ps


# ---------------------------------------------------------------- cross-validated fitting and selection
def fit_all():
    cache = load_cache()
    folds = sorted(set(kit.FOLDS.values())); models, P = {}, {}
    for f in folds:
        train = [k for k in kit.WELLS if kit.FOLDS[k] != f]
        models[f] = [fit(cache, train, s, **c) for c in CONFIGS for s in SEEDS]
        for k in kit.WELLS:
            if kit.FOLDS[k] == f:
                P[k] = predict(models[f], cache[k])
        print("fold", f, "trained", flush=True)
    thresholds = {}
    for f in folds:                           # threshold for fold f: tuned on the out-of-fold predictions of the OTHER folds
        other = [k for k in kit.WELLS if kit.FOLDS[k] != f]
        thresholds[f] = float(THRESHOLDS[int(np.argmax([proxy(cache, other, P, t) for t in THRESHOLDS]))])
    print("thresholds", thresholds)
    pickle.dump((models, thresholds), open(MODEL_FILE, "wb"))
    return models, thresholds


_FITTED = None


def select(key):
    global _FITTED
    if _FITTED is None:
        _FITTED = pickle.load(open(MODEL_FILE, "rb")) if MODEL_FILE.exists() else fit_all()
    models, thresholds = _FITTED
    f = kit.FOLDS.get(key)
    fitted = models[f] if f is not None else [m for v in models.values() for m in v]
    t = thresholds[f] if f is not None else float(np.mean(list(thresholds.values())))
    windows = well_inputs(key)
    return [(y, [c[2] for c, p, ok in zip(cands, ps, w["valid"]) if ok and p >= t])
            for (y, cands), ps, w in zip(kit.candidates(key), predict(fitted, windows), windows)]


if __name__ == "__main__":
    torch.set_num_threads(8)
    _FITTED = fit_all()
    for key in kit.WELLS:
        kit.write("pred_baseline", key, kit.baseline(key))
        kit.write("pred_sethead", key, select(key))
    base, new = kit.score("pred_baseline"), kit.score("pred_sethead")
    kit.paired(new, base)
