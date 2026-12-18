"""Instance-model inference: one probability plane per predicted curve, decoded independently."""
import argparse
import csv
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import joblib
import numpy as np
import torch

from dashlink import decode
from inference import HALO, windows
from instnet import InstNet
from predict import create_submission, evaluate, validate_cell
from trace import pack

cv2.setNumThreads(1)
RANKER = joblib.load(os.environ["RANKER"]) if os.environ.get("RANKER") else None
MODE = {"rank": os.environ.get("RANK", "score"), "merge": os.environ.get("MERGE") == "1"}


def load(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = InstNet(state["pixel.weight"].shape[1])
    model.load_state_dict(state)
    return model.eval().cuda().to(memory_format=torch.channels_last)


@torch.inference_mode()
def raw(model, half, h, w):
    x = torch.from_numpy(half).cuda()
    x = (1 - x.permute(2, 0, 1)[None].float() / 255).contiguous(memory_format=torch.channels_last)
    with torch.autocast("cuda"):
        outputs, ink = model(x, all_layers=False)
    scores, masks = outputs[-1]
    cut = (slice(HALO // 2, HALO // 2 + (h + 1) // 2), slice(0, (w + 1) // 2))
    return scores[0].float().sigmoid(), masks[0][:, cut[0], cut[1]].float().sigmoid(), ink[0, 0][cut].float().sigmoid()


def features(scores, masks, ink):
    """Per-query descriptors of mask quality, for the learned ranker."""
    hard = masks > .5
    f = hard.float()
    area = f.sum((1, 2))
    safe = area.clamp_min(1)
    rows = hard.any(2).float().sum(1)
    runs = (hard[:, :, 1:] & ~hard[:, :, :-1]).float().sum((1, 2)) + f[:, :, 0].sum(1)
    wide = torch.nn.functional.max_pool2d(f[None], 5, 1, 2)[0]
    inter = torch.einsum("qhw,phw->qp", f, wide)
    share = torch.maximum(inter / safe[:, None], inter.T / safe[None])
    share.fill_diagonal_(0)
    top = masks.max(0).values
    ys = torch.arange(masks.shape[1], device=masks.device, dtype=torch.float32)
    covered = hard.any(2)
    first = torch.where(covered, ys[None], ys[-1] + 1).min(1).values
    last = torch.where(covered, ys[None], -1.).max(1).values
    stronger = (share > .5) & (scores[None] > scores[:, None])
    return torch.stack([
        scores, (masks * f).sum((1, 2)) / safe, area, rows / masks.shape[1], runs / rows.clamp_min(1),
        area / rows.clamp_min(1), (ink[None] * f).sum((1, 2)) / safe, (f * (masks >= top[None])).sum((1, 2)) / safe,
        share.max(1).values, (share > .5).float().sum(1), stronger.float().sum(1),
        rows / (last - first + 1).clamp_min(1), (masks * (1 - f)).sum((1, 2)) / safe,
        (f * (ink[None] > .5)).sum((1, 2)) / safe, torch.full_like(scores, float(masks.shape[2])),
        (ink > .5).float().mean().expand(len(scores)), (scores > .5).float().sum().expand(len(scores)),
    ], 1)


def pairs(masks):
    """Pairwise descriptors telling a duplicate of one curve from two curves that overlap for a while."""
    f = (masks > .5).float()
    area = f.sum((1, 2)).clamp_min(1)
    wide = torch.nn.functional.max_pool2d(f[None], 5, 1, 2)[0]
    inter = torch.einsum("qhw,phw->qp", f, wide) / area[:, None]
    count = f.sum(2)
    present = count > 0
    xs = torch.arange(masks.shape[2], device=masks.device, dtype=torch.float32)
    centre = (f * xs).sum(2) / count.clamp_min(1)
    both = (present[:, None] & present[None]).float()
    common = both.sum(2)
    rows = present.float().sum(1).clamp_min(1)
    gap = (centre[:, None] - centre[None]).abs() * both
    safe = common.clamp_min(1)
    width = (count[:, None] - count[None]).abs() * both
    cols = [inter, inter.T, common / rows[:, None], common / rows[None], gap.sum(2) / safe,
            ((gap > 2) * both).sum(2) / safe, ((gap > 4) * both).sum(2) / safe, ((gap > 8) * both).sum(2) / safe,
            gap.amax(2), width.sum(2) / safe, common]
    return torch.stack(cols, 2)


@torch.inference_mode()
def planes(model, half, h, w, score, overlap, key=None, y=0):
    scores, masks, ink = raw(model, half, h, w)
    if os.environ.get("ORACLE"):
        # diagnostic only: pick, with the labels, the best query for each labelled curve
        from quality import match
        f, _ = match(key, y, h, masks)
        best = sorted(set(f.argmax(0).tolist())) if f.shape[1] else []
        return (masks[best] * 255).round().byte().cpu().numpy()
    hard = masks > .5
    area = hard.sum((1, 2)).float()
    conf = (masks * hard).sum((1, 2)) / area.clamp_min(1)
    rank = scores * conf if MODE["rank"] == "conf" else scores
    wide = torch.nn.functional.max_pool2d(hard[None].float(), 5, 1, 2)[0]
    inter = torch.einsum("qhw,phw->qp", hard.float(), wide)
    pick = torch.minimum if os.environ.get("SHARE") == "min" else torch.maximum
    share = pick(inter / area.clamp_min(1)[:, None], inter.T / area.clamp_min(1)[None])
    if RANKER is not None:
        rank = torch.from_numpy(RANKER["rank"].predict(features(scores, masks, ink).cpu().numpy())).to(scores)
        if "dup" in RANKER and not os.environ.get("NODUP"):
            q = len(scores)
            extra = torch.stack([rank[:, None].expand(q, q), rank[None].expand(q, q)], 2)
            table = torch.cat([pairs(masks), extra], 2).reshape(q * q, -1).cpu().numpy()
            share = torch.from_numpy(RANKER["dup"].predict(table).reshape(q, q)).to(scores)
    groups = []
    for i in rank.argsort(descending=True).tolist():
        if area[i] < 20:
            continue
        home = next((g for g in groups if share[i, g[0]] > overlap), None)
        if home is not None:
            home.append(i)
        elif rank[i] >= score:
            groups.append([i])
    if MODE["merge"]:
        out = [(masks[g] * rank[g, None, None]).sum(0) / rank[g].sum() for g in groups]
    else:
        out = [masks[g[0]] for g in groups]
    if not out:
        return np.zeros((0,) + tuple(masks.shape[1:]), np.uint8)
    return (torch.stack(out) * 255).round().byte().cpu().numpy()


def trace_window(args):
    y, h, w, stack, min_length = args
    curves = []
    blank = np.zeros_like(stack[:1])
    for plane in stack:
        chains = decode(np.concatenate([plane[None], blank]), h, w, threshold=127, min_fraction=0, mono=True)
        chains.sort(key=lambda c: next(p[1] for p in c if p is not None))
        curve, length = [], 0.
        for chain in chains:
            pts = np.array([p for p in chain if p is not None], dtype=float)
            length += np.hypot(*np.diff(pts, axis=0).T).sum()
            if curve:
                curve.append(None)
            curve.extend(chain)
        if length >= min_length:
            curves.append(curve)
    return y, curves


def run(weights, directory, test, count, offset, score, overlap, min_length):
    directory = Path(directory)
    directory.mkdir(exist_ok=True)
    if test:
        with Path("data/sample_submission.csv").open() as file:
            ids = [r["id"] for r in csv.DictReader(file)]
        paths = {p.stem: p for p in Path("data").glob("test_images_*/*.tif")}
    else:
        paths = {p.stem: p for p in Path("data/train_images_b12").glob("*.tif")}
        ids = sorted(paths)
        if os.environ.get("IDS"):
            ids = Path(os.environ["IDS"]).read_text().split()
    selected = ids[offset:][:count]
    todo = [key for key in selected if not (directory / f"{key}.json").exists()]
    if todo:
        model = load(weights)
        start = time.monotonic()
        with ProcessPoolExecutor(6) as pool:
            jobs = {}
            for key in todo:
                jobs[key] = [pool.submit(trace_window, (y, h, w, planes(model, half, h, w, score, overlap, key, y), min_length))
                             for y, h, w, half in windows(paths[key])]
                done = [k for k, v in jobs.items() if all(f.done() for f in v) or k != key and len(jobs) > 3]
                for k in done:
                    curves = pack([f.result() for f in jobs.pop(k)])
                    cell = json.dumps(curves, separators=(",", ":"), allow_nan=False)
                    validate_cell(k, cell)
                    tmp = directory / (k + ".tmp")
                    tmp.write_text(cell)
                    tmp.replace(directory / (k + ".json"))
                    print(k, len(curves), f"{time.monotonic()-start:.1f}s", flush=True)
            for k, v in jobs.items():
                curves = pack([f.result() for f in v])
                cell = json.dumps(curves, separators=(",", ":"), allow_nan=False)
                validate_cell(k, cell)
                tmp = directory / (k + ".tmp")
                tmp.write_text(cell)
                tmp.replace(directory / (k + ".json"))
    if not test:
        evaluate(directory, selected)
    elif len(selected) == len(ids):
        create_submission(directory, ids)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights")
    parser.add_argument("directory")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--count", type=int)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--score", type=float, default=.5)
    parser.add_argument("--overlap", type=float, default=.6)
    parser.add_argument("--min-length", type=float, default=60)
    run(**vars(parser.parse_args()))
