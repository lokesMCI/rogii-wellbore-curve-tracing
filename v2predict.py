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


def well_windows(model, key, threshold, flip):
    m = wells.meta(key)
    for y in range(0, m["height"], WINDOW):
        h = min(WINDOW, m["height"] - y)
        planes = []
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
        stack = torch.cat(planes) if planes else torch.zeros((0, 1, 1))
        yield y, h, m["width"], (stack * 255).round().byte().cpu().numpy()


def run(weights, directory, ids, test, threshold, min_length, flip):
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
                jobs = [pool.submit(trace_window, (y, h, w, stack, min_length))
                        for y, h, w, stack in well_windows(model, key, threshold, flip)]
                curves = pack([f.result() for f in jobs])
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
    run(**vars(parser.parse_args()))
