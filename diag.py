"""Diagnose where the instance model loses curves: mask quality, query score, or duplicates."""
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from instpredict import load
from insttrain import Windows, collate

random.seed(5)
paths = sorted(Path("data/train_images_b12").glob("*.tif"))
want = sys.argv[2]
keep = []
for p in paths:
    with Image.open(p) as im:
        if {"1": "bilevel", "P": "palette"}.get(im.mode, "rgb") == want:
            keep.append(p)
data = Windows(keep, 60)
data.groups = {k: keep for k in ("rgb", "bilevel", "palette")}
model = load(sys.argv[1])
rows = []
qs = []
counts = []
for i in range(60):
    half, masks, valid = data[i]
    if not len(masks):
        continue
    batch, _, _ = collate([(half, masks, valid)])
    x = (1 - batch.cuda().permute(0, 3, 1, 2).float() / 255).contiguous(memory_format=torch.channels_last)
    with torch.inference_mode(), torch.autocast("cuda"):
        out, _ = model(x, all_layers=False)
    scores, logits = out[-1]
    h, w = valid.shape
    v = valid.cuda()
    pred = (logits[0, :, :h, :w] > 0) & v
    wide = torch.nn.functional.max_pool2d(pred[None].float(), 5, 1, 2)[0]
    gt = masks.cuda().float()
    gwide = torch.nn.functional.max_pool2d(gt[None], 5, 1, 2)[0]
    recall = torch.einsum("qhw,ghw->qg", wide, gt) / gt.sum((1, 2))[None]
    precision = torch.einsum("qhw,ghw->qg", pred.float(), gwide) / pred.sum((1, 2)).clamp_min(1)[:, None]
    f = 2 * recall * precision / (recall + precision + 1e-6)
    s = scores[0].float().sigmoid()
    best = f.argmax(0)
    counts.append((len(masks), int((s > .7).sum())))
    for g in range(len(masks)):
        q = best[g]
        dup = int(((f[:, g] > .5) & (s > .7)).sum())
        good = f[:, g] > .5
        rows.append((float(f[q, g]), float(recall[q, g]), float(precision[q, g]), float(s[q]), dup,
                     float(s[good].max()) if good.any() else -1, int(good.sum())))
    own = f.max(1).values
    for q in range(len(s)):
        qs.append((float(s[q]), float(own[q]), float(pred[q].sum()), float(logits[0, q, :h, :w].sigmoid()[pred[q]].mean()) if pred[q].any() else 0))
r = np.array(rows)
print(want, "gt curves", len(r), "mean gt/window", np.mean([c[0] for c in counts]), "kept queries/window", np.mean([c[1] for c in counts]))
for t in (.5, .7, .85):
    print(f"best-F>{t}: {np.mean(r[:,0]>t):.3f}   and score>.7: {np.mean((r[:,0]>t)&(r[:,3]>.7)):.3f}")
print("mean recall", r[:, 1].mean().round(3), "precision", r[:, 2].mean().round(3))
print("gt with >=2 kept queries at F>.5:", np.mean(r[:, 4] >= 2).round(3))
bad = r[r[:, 0] < .5]
print("failures: mean recall", bad[:, 1].mean().round(3), "precision", bad[:, 2].mean().round(3))
print("any F>.5 query with score>.7/.5/.3/.1:", [float(np.mean(r[:, 5] > t).round(3)) for t in (.7, .5, .3, .1)], "mean #queries F>.5 per gt", r[:, 6].mean().round(2))
q = np.array(qs)
q = q[q[:, 2] > 20]
print("queries with area>20:", len(q))
for lo, hi in ((0, .1), (.1, .3), (.3, .5), (.5, .7), (.7, .9), (.9, 1.01)):
    m = (q[:, 0] >= lo) & (q[:, 0] < hi)
    print(f"score {lo}-{hi}: n={m.sum()} frac matching a gt at F>.5: {np.mean(q[m, 1] > .5):.3f} mean maskconf {q[m, 3].mean():.3f}")
