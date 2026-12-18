"""Build native-scale training crops with zone masking. Keep b12 separate."""
import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None  # The organizer supplies very tall TIFFs.
csv.field_size_limit(100_000_000)
cv2.setNumThreads(1)
DATA = Path("data")
SIZE = 512


def labels(key):
    with (DATA / "labels" / f"{key}.csv").open() as file:
        return next(csv.DictReader(file))


def segments(curve):
    points = []
    for point in curve + [None]:
        if point is not None:
            points.append(point)
        else:
            if len(points) >= 2:
                yield np.asarray(points, dtype=np.float32)
            points = []


def ink(rgb, points):
    # Vote on local chromatic evidence, allowing a few pixels of hand-label error.
    x, y = points.T
    inside = (x >= 0) & (y >= 0) & (x < SIZE) & (y < SIZE)
    if not inside.any():
        return 0
    offsets = np.arange(-2, 3)
    xs = np.clip(x[inside, None] + offsets, 0, SIZE - 1).astype(int)
    ys = np.clip(y[inside, None] + offsets, 0, SIZE - 1).astype(int)
    pixels = rgb[ys[:, :, None], xs[:, None, :]].astype(np.int16)
    evidence = (pixels * 3 - pixels.sum(-1, keepdims=True, dtype=np.int16)).max((1, 2))
    votes = (evidence > 100).mean(0)
    return int(votes.argmax()) + 1 if votes.max() >= .24 else 0


def draw_target(rgb, parts, zones, origin):
    mask = np.zeros((SIZE, SIZE), np.uint8)
    for rect in zones:
        a, b = np.rint(rect.reshape(2, 2) - origin).astype(int)
        cv2.rectangle(mask, a, b, 128, -1)
    for part in parts:
        start, stop = np.searchsorted(part[:, 1], [origin[1], origin[1] + SIZE])
        points = part[max(0, start - 1): stop + 1] - origin
        if len(points) < 2 or points[:, 0].max() < 0 or points[:, 0].min() >= SIZE:
            continue
        cls = ink(rgb, points)
        line = np.zeros_like(mask)
        cv2.polylines(line, [np.rint(points).astype(np.int32)], False, 1 << cls, 3)
        mask |= line
    return mask


def prepare(job):
    path, count = job
    target = Path("crops") / (path.stem + ".npy")
    if target.exists():
        return
    rng = np.random.default_rng(int(path.stem, 16))
    row = labels(path.stem)
    zones = np.asarray(json.loads(row["zone"]))
    parts = [part for curve in json.loads(row["curves"]) for part in segments(curve)]
    weights = np.array([len(p) for p in parts], dtype=float)
    crops = []
    with Image.open(path) as image:
        for index in rng.choice(len(parts), count, p=weights / weights.sum()):
            part = parts[index]
            center = part[rng.integers(len(part))]
            x, y = np.maximum(0, np.minimum(np.asarray(image.size) - SIZE,
                                            center.astype(int) - rng.integers(56, SIZE - 56, 2)))
            rgb = np.asarray(image.crop((x, y, x + SIZE, y + SIZE)).convert("RGB"))
            mask = draw_target(rgb, parts, zones, np.array([x, y]))
            # Area average keeps faint strokes. Take the union of labels within each pixel.
            half = cv2.resize(rgb, (SIZE // 2, SIZE // 2), interpolation=cv2.INTER_AREA)
            bits = mask[::2, ::2] | mask[1::2, ::2] | mask[::2, 1::2] | mask[1::2, 1::2]
            crops.append(np.dstack((half, bits)))
    temp = target.with_suffix(".part.npy")
    np.save(temp, np.stack(crops))
    temp.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    Path("crops").mkdir(exist_ok=True)
    files = sorted(p for p in DATA.glob("train_images_b*/*.tif") if p.parent.name != "train_images_b12")
    with ProcessPoolExecutor(args.workers) as pool:
        for i, _ in enumerate(pool.map(prepare, [(p, args.count) for p in files]), 1):
            if i % 20 == 0 or i == len(files):
                print(f"Prepared {i} of {len(files)}", flush=True)


if __name__ == "__main__":
    main()
