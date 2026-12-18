"""Decoder ceiling: decode ground-truth-rendered half-scale masks and score them."""
import json, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import cv2, numpy as np, pandas as pd
from PIL import Image
from data import metric
from prepare import labels, segments
from trace import decode, pack
Image.MAX_IMAGE_PIXELS = None

def one(key):
    with Image.open(f"data/train_images_b12/{key}.tif") as im:
        w, h = im.size
    row = labels(key)
    outs = []
    curves = [[s for s in segments(c)] for c in json.loads(row["curves"])]
    for y in range(0, h, 1600):
        hh = min(1600, h - y)
        m = np.zeros(((hh + 1) // 2, (w + 1) // 2), np.uint8)
        for c in curves:
            for s in c:
                if s[:, 1].max() < y - 5 or s[:, 1].min() > y + hh + 5:
                    continue
                cv2.polylines(m, [np.rint((s - [0, y]) / 2).astype(np.int32)], False, 255, 2)
        probs = np.stack([m] + [np.zeros_like(m)] * 4)
        outs.append((y, decode(probs, hh, w, mono=True, threshold=145, min_fraction=float(sys.argv[1]))))
    return key, json.dumps(pack(outs), separators=(",", ":"))

if __name__ == "__main__":
    ids = sorted(p.stem for p in Path("data/train_images_b12").glob("*.tif"))[:16]
    with ProcessPoolExecutor(6) as ex:
        res = dict(ex.map(one, ids))
    sol = pd.DataFrame([labels(k) for k in ids])
    sub = pd.DataFrame({"id": ids, "curves": [res[k] for k in ids]})
    r = metric.score_per_well(sol, sub, "id", n_jobs=4, details=True)
    f = pd.DataFrame.from_dict(r, orient="index", columns=["PQ", "paired", "missed", "spurious"])
    print(f.round(3)); print(f.mean())
