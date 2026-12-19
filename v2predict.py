"""v2 inference: every well is read through wells.get_window, one mask per kept query, decoded independently.

Writes <dir>/<id>.json (curves) and, with --dump, <dir>/<id>.npz candidate tables for calibration and fusion.
"""
import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

import wells
from instpredict import trace_window
from data import metric
from predict import create_submission, evaluate, validate_cell
from trace import pack
from v2net import CurveFormer

WINDOW, HALO, ROWS = 1600, 64, 1728
MAX_WIDTH, OVERLAP = 2560, 512


def load(path):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    model = CurveFormer(**saved["config"], pretrained=False)
    model.load_state_dict(saved["ema"])
    return model.eval().cuda()


@torch.inference_mode()
def candidates(model, image, real, flip=False):
    """Scores (exists, quality) and input-size mask probabilities of all queries for one window tile."""
    x = torch.from_numpy(image).cuda().permute(2, 0, 1)[None].float() / 255
    v = torch.from_numpy(real).cuda()[None]
    if flip:
        x, v = x.flip(3), v.flip(2)
    with torch.autocast("cuda"):
        outputs, pixels, _ = model(x, v, all_layers=False)
    exists, quality, _, emb = outputs[-1]
    masks = model.render(emb[0].float(), pixels[0].float()).sigmoid()
    if flip:
        masks = masks.flip(2)
    return exists[0].float().sigmoid(), quality[0].float().sigmoid(), masks


def tiles(width):
    if width <= MAX_WIDTH:
        return [(0, -(-width // 64) * 64)]
    lefts = list(range(0, width - MAX_WIDTH, MAX_WIDTH - OVERLAP)) + [(width - MAX_WIDTH + 63) // 64 * 64]
    return [(left, MAX_WIDTH) for left in lefts]


def select(exists, quality, masks, threshold):
    p = exists * quality
    area = (masks > .5).sum((1, 2))
    keep = (p >= threshold) & (area >= 20)
    return keep.nonzero().flatten()


def trace_all(args):
    """Like trace_window but keeps one entry per mask (None when nothing is traced) and the traced length."""
    y, h, w, stack = args
    out = []
    for plane in stack:
        _, curves = trace_window((y, h, w, plane[None], 0))
        if not curves:
            out.append(None)
            continue
        out.append(curves[0])
    return y, out


def length(curve):
    total, prev = 0., None
    for p in curve:
        if p is not None and prev is not None:
            total += ((p[0] - prev[0]) ** 2 + (p[1] - prev[1]) ** 2) ** .5
        prev = p
    return total


def well_windows(model, key, threshold, flip):
    m = wells.meta(key)
    first = m["top"] // WINDOW * WINDOW
    for y in range(first, min(m["height"], m["top"] + 2 * m["rows"]), WINDOW):
        h = min(WINDOW, m["height"] - y)
        planes, scores = [], []
        for left, width in tiles(m["width"]):
            image, real = wells.get_window(key, y - HALO, left, width, ROWS)
            exists, quality, masks = candidates(model, image, real)
            if flip:
                e2, q2, m2 = candidates(model, image, real, True)
                exists, quality, masks = (exists + e2) / 2, (quality + q2) / 2, (masks + m2) / 2
            keep = select(exists, quality, masks, threshold)
            cut = masks[keep][:, HALO // 2:HALO // 2 + (h + 1) // 2]
            full = torch.zeros((len(keep), cut.shape[1], (m["width"] + 1) // 2), device=cut.device)
            a = left // 2
            b = min(full.shape[2], a + cut.shape[2])
            # a tile owns its columns up to the middle of the overlap with its neighbours
            lo = 0 if left == 0 else OVERLAP // 4
            hi = cut.shape[2] if left + width >= m["width"] else cut.shape[2] - OVERLAP // 4
            full[:, :, a + lo:min(b, a + hi)] = cut[:, :, lo:min(hi, b - a)]
            planes.append(full)
            scores.append(torch.stack([exists[keep], quality[keep]], 1))
        stack = torch.cat(planes) if planes else torch.zeros((0, 1, 1))
        scores = torch.cat(scores).cpu().numpy() if scores else np.zeros((0, 2))
        yield y, h, m["width"], (stack * 255).round().byte().cpu().numpy(), scores


EVERYWHERE = np.array([[-1e9, -1e9, 1e9, 1e9]])


def sampled(curve):
    """The curve as the metric sees it (1 px resampling, pieces under 50 px removed), or None."""
    parts, part = [], []
    for p in list(curve) + [None]:
        if p is None:
            if len(part) >= 2:
                parts.append(np.array(part, float))
            part = []
        else:
            part.append(p)
    return metric._prepare(parts, EVERYWHERE) if parts else None


def choose(windows, threshold, min_length, score=None, same=None):
    """Curves of one well from its candidate table: [(y, [(exists, quality, curve), ...]), ...].

    same: a candidate is dropped when its metric F against a better-scored kept candidate reaches this value,
    i.e. the two would compete for the same annotated curve."""
    out = []
    for y, cands in windows:
        keep = []
        for e, q, curve in cands:
            p = e * q if score is None else score(e, q)
            if curve is not None and p >= threshold and length(curve) >= min_length:
                keep.append((p, curve))
        if same is not None and len(keep) > 1:
            keep.sort(key=lambda item: -item[0])
            kept = []
            for p, curve in keep:
                c = sampled(curve)
                if c is None or all(metric._pair_f(c, k) < same for _, _, k in kept if k is not None):
                    kept.append((p, curve, c))
            keep = [(p, curve) for p, curve, _ in kept]
        out.append((y, [curve for _, curve in keep]))
    return pack(out)


def run(weights, directory, ids, test, threshold, min_length, flip, dump):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if test:
        with Path("data/sample_submission.csv").open() as file:
            selected = [r["id"] for r in csv.DictReader(file)]
    else:
        selected = Path(ids).read_text().split()
    todo = [key for key in selected if not (directory / f"{key}.json").exists()]
    if todo:
        model = load(weights)
        start = time.monotonic()
        with ProcessPoolExecutor(6) as pool:
            for key in todo:
                jobs = [(pool.submit(trace_all, (y, h, w, stack)), scores)
                        for y, h, w, stack, scores in well_windows(model, key, dump if dump else threshold, flip)]
                table = []
                for job, scores in jobs:
                    y, traced = job.result()
                    table.append((y, [(round(float(e), 4), round(float(q), 4), c) for (e, q), c in zip(scores, traced)]))
                if dump:
                    (directory / (key + ".cand.json")).write_text(json.dumps(table, separators=(",", ":")))
                curves = choose(table, threshold, min_length)
                cell = json.dumps(curves, separators=(",", ":"), allow_nan=False)
                validate_cell(key, cell)
                tmp = directory / (key + ".tmp")
                tmp.write_text(cell)
                tmp.replace(directory / (key + ".json"))
                print(key, len(curves), f"{time.monotonic()-start:.1f}s", flush=True)
    if not test:
        evaluate(directory, selected)
    else:
        create_submission(directory, selected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights")
    parser.add_argument("directory")
    parser.add_argument("--ids", default="dev30.txt")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--threshold", type=float, default=.4)
    parser.add_argument("--min-length", type=float, default=60)
    parser.add_argument("--flip", action="store_true")
    parser.add_argument("--dump", type=float, default=0, help="also write every candidate scoring at least this")
    run(**vars(parser.parse_args()))
