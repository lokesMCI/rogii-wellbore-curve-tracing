"""Ceiling for a full-resolution decode(rgb, prob) module using ground-truth-rendered masks."""
import importlib, json, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import cv2, numpy as np, pandas as pd
from PIL import Image
from data import metric
from prepare import labels, segments
Image.MAX_IMAGE_PIXELS = None
cv2.setNumThreads(1)
mod = importlib.import_module(sys.argv[1])

def one(key):
    row = labels(key)
    curves = [list(segments(c)) for c in json.loads(row["curves"])]
    slots = []
    with Image.open(f"data/train_images_b12/{key}.tif") as im:
        w, h = im.size
        for y in range(0, h, 1600):
            hh = min(1600, h - y)
            rgb = np.asarray(im.crop((0, y, w, y + hh)).convert("RGB"))
            m = np.zeros((hh, w), np.uint8)
            for c in curves:
                for s in c:
                    if s[:, 1].max() >= y - 5 and s[:, 1].min() <= y + hh + 5:
                        cv2.polylines(m, [np.rint(s - [0, y]).astype(np.int32)], False, 1, 3)
            out = mod.decode(rgb, m.astype(np.float32))
            for i, c in enumerate(out):
                while len(slots) <= i:
                    slots.append([])
                if slots[i]:
                    slots[i].append(None)
                slots[i].extend([[round(float(p[0]), 1), round(float(p[1]) + y, 1)] if p is not None else None for p in c])
    return key, json.dumps(slots, separators=(",", ":"))

if __name__ == "__main__":
    ids = sorted(p.stem for p in Path("data/train_images_b12").glob("*.tif"))[:16]
    with ProcessPoolExecutor(7) as ex:
        res = dict(ex.map(one, ids))
    sol = pd.DataFrame([labels(k) for k in ids])
    sub = pd.DataFrame({"id": ids, "curves": [res[k] for k in ids]})
    r = metric.score_per_well(sol, sub, "id", n_jobs=4, details=True)
    f = pd.DataFrame.from_dict(r, orient="index", columns=["PQ", "paired", "missed", "spurious"])
    print(f.round(3)); print(f.mean())
