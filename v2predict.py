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
        outputs, pixels, ink = model(x, v, all_layers=False)
    exists, quality, _, emb = outputs[-1]
    masks = model.render(emb[0].float(), pixels[0].float()).sigmoid()
    ink = ink[0, 0].float().sigmoid()
    if flip:
        masks, ink = masks.flip(2), ink.flip(1)
    candidates.ink, candidates.emb = ink, emb[0].float()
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
        planes, scores, feats, embs = [], [], [], []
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
            feats.append(evidence(masks, keep, candidates.ink, exists * quality, left, lo, hi, cut.shape[2]))
            embs.append(candidates.emb[keep])
        stack = torch.cat(planes) if planes else torch.zeros((0, 1, 1))
        scores = torch.cat(scores).cpu().numpy() if scores else np.zeros((0, 2))
        well_windows.extra.append((torch.cat(feats).cpu().numpy() if feats else np.zeros((0, 12)),
                                   torch.cat(embs).cpu().numpy().astype(np.float16) if embs else np.zeros((0, 65), np.float16)))
        yield y, h, m["width"], (stack * 255).round().byte().cpu().numpy(), scores


well_windows.extra = []


def evidence(masks, keep, ink, p, left, lo, hi, width):
    """Mask evidence of the kept queries of one tile: N,12.

    mean probability inside the mask, area, stability (IoU of the mask at .35 and .65), share of its pixels where it
    is the strongest query, share where a better-scored query also claims the pixel, mean ink probability inside,
    share of the tile's ink it covers, share of its area in the tile's owned columns, query index, tile left,
    share of area in the left / right seam band."""
    if not len(keep):
        return torch.zeros((0, 12), device=masks.device)
    hard = masks > .5
    top = masks.argmax(0)
    order = torch.where(hard, p[:, None, None], torch.zeros((), device=masks.device)).max(0).values
    inked = (ink > .5).sum().clamp(min=1)
    rows = []
    for i in keep.tolist():
        m, h = masks[i], hard[i]
        area = h.sum().clamp(min=1)
        wide, narrow = (m > .35), (m > .65)
        own = h[:, lo:hi].sum() / area
        rows.append(torch.stack([m[h].mean() if h.any() else m.max(), area.float(), narrow.sum() / wide.sum().clamp(min=1),
                                 (h & (top == i)).sum() / area, (h & (order > p[i])).sum() / area,
                                 ink[h].mean() if h.any() else ink.new_zeros(()), (h & (ink > .5)).sum() / inked, own,
                                 ink.new_tensor(float(i)), ink.new_tensor(float(left)),
                                 h[:, :lo + 128].sum() / area if lo else ink.new_zeros(()),
                                 h[:, hi - 128:].sum() / area if hi < width else ink.new_zeros(())]))
    return torch.stack(rows)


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
                extra, well_windows.extra = well_windows.extra, []
                table = []
                for job, scores in jobs:
                    y, traced = job.result()
                    table.append((y, [(round(float(e), 4), round(float(q), 4), c) for (e, q), c in zip(scores, traced)]))
                if dump:
                    (directory / (key + ".cand.json")).write_text(json.dumps(table, separators=(",", ":")))
                    (directory / (key + ".feat.json")).write_text(json.dumps(
                        [np.round(f, 4).tolist() for f, _ in extra], separators=(",", ":")))
                    np.savez_compressed(directory / (key + ".emb.npz"), *[e for _, e in extra])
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
