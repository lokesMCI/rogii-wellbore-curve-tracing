"""Near-duplicate audit: validation (b12) and calibration wells against training wells.

Signature: three 32x32 grey thumbnails of 512 half-resolution rows (top, middle, bottom of the cached range).
Reports pairs with the same scan width whose thumbnails correlate above 0.9.
"""
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

import wells

cv2.setNumThreads(1)


def signature(key):
    m = wells.meta(key)
    chunks = (m["rows"] - 1) // wells.CHUNK + 1
    out = []
    for k in sorted({0, chunks // 2, max(0, chunks - 2)}):
        grey = cv2.imread(str(wells.CACHE / key / f"{k}.png"), cv2.IMREAD_GRAYSCALE)
        small = cv2.resize(grey, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
        small -= small.mean()
        out.append(small / (np.linalg.norm(small) + 1e-6))
    while len(out) < 3:
        out.append(out[-1])
    return key, m["width"], m["height"], np.stack(out)


def main():
    with open("data/train_manifest.csv") as file:
        part = {r["id"]: r["part"] for r in csv.DictReader(file)}
    keys = sorted(p.parent.name for p in wells.CACHE.glob("*/meta.json") if p.parent.name in part)
    with ProcessPoolExecutor(3) as pool:
        table = list(pool.map(signature, keys, chunksize=64))
    held = set(Path("val.txt").read_text().split()) | set(Path("cal.txt").read_text().split())
    train = [t for t in table if t[0] not in held]
    sigs = np.stack([t[3] for t in train])
    widths = np.array([t[1] for t in train])
    found = 0
    for key, width, height, sig in table:
        if key not in held:
            continue
        same = np.flatnonzero(widths == width)
        if not len(same):
            continue
        # any of the three thumbnails against any thumbnail of the other well
        corr = np.einsum("ad,nbd->nab", sig, sigs[same]).reshape(len(same), -1).max(1)
        for i in np.flatnonzero(corr > .9):
            found += 1
            print(key, part[key], "~", train[same[i]][0], part[train[same[i]][0]], f"corr {corr[i]:.3f}", "heights", height, train[same[i]][2])
    print("held-out wells", len(held), "training wells", len(train), "suspect pairs", found)


if __name__ == "__main__":
    main()
