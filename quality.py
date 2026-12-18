"""Fit a ranker that predicts each query mask's match quality (F against its best labelled curve)."""
import json
import sys
from pathlib import Path

import cv2
import joblib
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor

from inference import windows
from instpredict import features, load, pairs, raw
from prepare import labels, segments


TRUTH = {}
PAIRS = []
KEYS = []


def truth(key):
    if key not in TRUTH:
        row = labels(key)
        curves = [list(segments(c)) for c in json.loads(row["curves"])]
        TRUTH[key] = curves, np.asarray(json.loads(row["zone"]), dtype=np.float32).reshape(-1, 4)
    return TRUTH[key]


def match(key, y, h, masks):
    """F of every query mask against every labelled curve of this window, and the zone share of each mask."""
    curves, zones = truth(key)
    if True:
        hh, ww = masks.shape[1:]
        origin = np.array([0, y], np.float32)
        valid = np.zeros((hh, ww), np.uint8)
        for z in zones:
            a = np.floor((z[:2] - origin) / 2).astype(int)
            b = np.ceil((z[2:] - origin) / 2).astype(int)
            cv2.rectangle(valid, tuple(a.tolist()), tuple(b.tolist()), 1, -1)
        gts = []
        for curve in curves:
            mask = np.zeros((hh, ww), np.uint8)
            for s in curve:
                if s[:, 1].max() >= y - 8 and s[:, 1].min() <= y + h + 8:
                    cv2.polylines(mask, [np.rint((s - origin) / 2).astype(np.int32)], False, 1, 1)
            mask &= valid
            if mask.sum() >= 12:
                gts.append(mask)
        v = torch.from_numpy(valid).cuda().float()
        hard = (masks > .5).float()
        inside = (hard * v).sum((1, 2)) / hard.sum((1, 2)).clamp_min(1)
        if not gts:
            return torch.zeros((len(masks), 0), device=masks.device), inside
        if gts:
            gt = torch.from_numpy(np.stack(gts)).cuda().float()
            pool = lambda t: torch.nn.functional.max_pool2d(t[None], 5, 1, 2)[0]
            recall = torch.einsum("qhw,ghw->qg", pool(hard), gt) / gt.sum((1, 2))[None]
            precision = torch.einsum("qhw,ghw->qg", hard * v, pool(gt)) / (hard * v).sum((1, 2)).clamp_min(1)[:, None]
            return 2 * recall * precision / (recall + precision + 1e-6), inside


def collect(model, key):
    out = []
    for y, h, w, half in windows(Path(f"data/train_images_b12/{key}.tif")):
        scores, masks, ink = raw(model, half, h, w)
        feats = features(scores, masks, ink).cpu().numpy()
        f, inside = match(key, y, h, masks)
        target = f.max(1).values.cpu().numpy() if f.shape[1] else np.zeros(len(feats), np.float32)
        use = ((inside > .8) & ((masks > .5).sum((1, 2)) >= 20)).cpu().numpy()
        if f.shape[1]:
            owner = f.argmax(1).cpu().numpy()
            good = np.flatnonzero(use & (target > .5))
            table = pairs(masks).cpu().numpy()
            for i in good:
                for j in good:
                    if i != j:
                        PAIRS.append((key, i, j, y, *table[i, j], float(owner[i] == owner[j])))
        KEYS.extend([(key, y, i) for i in np.flatnonzero(use)])
        out.append(np.column_stack([feats, target])[use])
    return np.concatenate(out) if out else np.zeros((0, 18))


if __name__ == "__main__":
    weights, output = sys.argv[1:3]
    skip = set(Path(sys.argv[3]).read_text().split()) if len(sys.argv) > 3 else set()
    model = load(weights)
    keys = [p.stem for p in sorted(Path("data/train_images_b12").glob("*.tif")) if p.stem not in skip]
    data = np.concatenate([collect(model, k) for k in keys])
    x, t = data[:, :-1], data[:, -1]
    cut = int(len(x) * .85)
    ranker = HistGradientBoostingRegressor(max_iter=300, learning_rate=.05, max_leaf_nodes=15, l2_regularization=1.)
    ranker.fit(x[:cut], t[:cut])
    p = ranker.predict(x[cut:])
    print(len(x), "queries from", len(keys), "wells; tail check corr", np.corrcoef(p, t[cut:])[0, 1].round(3),
          "raw-score corr", np.corrcoef(x[cut:, 0], t[cut:])[0, 1].round(3), "mean target", t.mean().round(3))
    ranker.fit(x, t)
    # duplicate model: pair descriptors plus the two predicted qualities
    quality = {k: v for k, v in zip(KEYS, ranker.predict(x))}
    rows = np.array([[*p[4:-1], quality[(p[0], p[3], p[1])], quality[(p[0], p[3], p[2])], p[-1]] for p in PAIRS], dtype=np.float32)
    px, pt = rows[:, :-1], rows[:, -1]
    cut = int(len(px) * .85)
    dup = HistGradientBoostingRegressor(max_iter=300, learning_rate=.05, max_leaf_nodes=15, l2_regularization=1.)
    dup.fit(px[:cut], pt[:cut])
    guess = dup.predict(px[cut:]) > .5
    print(len(px), "pairs; duplicate share", pt.mean().round(3), "tail accuracy", (guess == (pt[cut:] > .5)).mean().round(4),
          "share>.6 rule accuracy", ((np.maximum(px[cut:, 0], px[cut:, 1]) > .6) == (pt[cut:] > .5)).mean().round(4))
    dup.fit(px, pt)
    joblib.dump({"rank": ranker, "dup": dup}, output)
