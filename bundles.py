"""Training data for the repeated seven/eight-trace log layout."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from prepare import labels, segments, DATA

ROWS, COLS = 400, 192


def roi(width):
    return round(.442 * width), round(.656 * width)


def extract(path):
    out = Path("bundles") / (path.stem + ".npz")
    if out.exists():
        return
    with Image.open(path) as image:
        w, h = image.size
        if not 1500 <= w <= 2600 or h < 6400:
            return
        x0, x1 = roi(w)
        row = labels(path.stem)
        zones = np.array(json.loads(row["zone"]))
        region = zones[(zones[:, 0] < w*.57) & (zones[:, 2] > w*.51)]
        if not len(region):
            return
        curves = json.loads(row["curves"])
        lines = []
        for curve in curves:
            parts = list(segments(curve))
            if not parts:
                continue
            median = np.median(np.concatenate([a[:, 0] for a in parts]))
            if x0 <= median <= x1:
                lines.append(parts)
        rng = np.random.default_rng(int(path.stem, 16))
        n = h // 1600
        candidates = rng.choice(n, min(n, 36 if len(lines) >= 7 else 4), replace=False)
        images, targets, counts = [], [], []
        for idx in sorted(candidates):
            start = idx * 1600
            if not np.any((region[:, 1] < start + 300) & (region[:, 3] > start + 1300)):
                continue
            rows = start + np.arange(ROWS) * 4 + 1.5
            paths = []
            for parts in lines:
                x = np.full(ROWS, np.nan)
                for part in parts:
                    if part[-1, 1] < start or part[0, 1] >= start + 1600:
                        continue
                    valid = (rows >= part[0, 1]) & (rows <= part[-1, 1])
                    x[valid] = np.interp(rows[valid], part[:, 1], part[:, 0])
                if np.isfinite(x).mean() > .65:
                    paths.append((x - x0) * COLS / (x1 - x0) - .5)
            count = len(paths)
            target = np.zeros((8, ROWS), np.float32)
            if count in (7, 8):
                centers = [np.nanmedian(x) for x in paths]
                if np.ptp(centers) > 55:
                    continue
                for i, slot in enumerate(np.argsort(centers)):
                    x = paths[slot]
                    ok = np.flatnonzero(np.isfinite(x))
                    target[i] = np.interp(np.arange(ROWS), ok, x[ok])
            elif count >= 5:
                continue
            else:
                count = 0
            crop = image.crop((x0, start, x1, start + 1600)).convert("RGB")
            images.append(cv2.resize(np.asarray(crop), (COLS, ROWS), interpolation=cv2.INTER_AREA))
            targets.append(target)
            counts.append(count)
        if images:
            np.savez(out, images=np.array(images), targets=np.array(targets), counts=np.array(counts))


if __name__ == "__main__":
    Path("bundles").mkdir(exist_ok=True)
    files = sorted(DATA.glob("train_images_b0*/*.tif"))
    with ProcessPoolExecutor(4) as pool:
        for i, _ in enumerate(pool.map(extract, files), 1):
            if i % 50 == 0:
                print(i, flush=True)
