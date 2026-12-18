"""Overfit gate: on the fixed windows of an --overfit run, compare the kept masks with the labels (metric-style F)."""
import json
import sys

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

import v2train
from v2net import metric_f
from v2predict import candidates, load

run = sys.argv[1]
model = load(f"runs/{run}/state.pt")
scores = []
for well, top, left, width in json.loads(open(f"runs/{run}/fixed.json").read()):
    image, masks, zone, real = v2train.draw(well, top, left, width)
    exists, quality, prob = candidates(model, image, real)
    gt = torch.from_numpy(masks).cuda().float()
    v = torch.from_numpy(zone).cuda().float()
    hard = (prob > .5).float()
    keep = ((exists * quality >= .4) & ((hard * v).sum((1, 2)) >= 25)).nonzero().flatten()  # the metric ignores traces outside the zone
    f = torch.zeros((len(keep), len(gt)))
    for j in range(len(gt) if len(keep) else 0):
        f[:, j] = metric_f(prob[keep].logit(), gt[j][None].expand(len(keep), -1, -1), v).cpu()
    rows, cols = linear_sum_assignment(-f.numpy())
    good = f[rows, cols]
    paired = good[good >= .5]
    pq = 2 * paired.sum().item() / max(1, len(gt) + len(keep))
    scores.append(pq)
    print(well, top, "curves", len(gt), "kept", len(keep), "paired", len(paired), "PQ-like", round(pq, 4), flush=True)
print("mean", np.mean(scores))
