"""Score a full-resolution decode(rgb, prob) module on b12 wells with network foreground."""
import argparse, importlib, json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import cv2, numpy as np, pandas as pd
from PIL import Image
from data import metric
from prepare import labels
from inference import load_model, predict, windows
Image.MAX_IMAGE_PIXELS = None
cv2.setNumThreads(1)

def work(args):
    name, path, y, h, w, fg = args
    mod = importlib.import_module(name)
    with Image.open(path) as im:
        rgb = np.asarray(im.crop((0, y, w, y + h)).convert("RGB"))
    prob = cv2.resize(fg, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
    return [[[round(float(p[0]), 1), round(float(p[1]) + y, 1)] if p is not None else None for p in c]
            for c in mod.decode(rgb, prob)]

def merge(windows_out):
    slots = []
    for out in windows_out:
        for i, c in enumerate(out):
            while len(slots) <= i:
                slots.append([])
            if slots[i]:
                slots[i].append(None)
            slots[i].extend(c)
    return slots

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("weights"); ap.add_argument("module")
    ap.add_argument("--count", type=int, default=16); ap.add_argument("--offset", type=int, default=0)
    a = ap.parse_args()
    model = load_model(a.weights)
    paths = sorted(Path("data/train_images_b12").glob("*.tif"))[a.offset:][:a.count]
    res = {}
    with ProcessPoolExecutor(6) as ex:
        for path in paths:
            futures = []
            for y, h, w, half in windows(path):
                fg = predict(model, [half])[0, 0, :(h + 1) // 2, :(w + 1) // 2]
                futures.append(ex.submit(work, (a.module, str(path), y, h, w, fg)))
            res[path.stem] = futures
        res = {k: json.dumps(merge([f.result() for f in v]), separators=(",", ":")) for k, v in res.items()}
    ids = list(res)
    sol = pd.DataFrame([labels(k) for k in ids])
    sub = pd.DataFrame({"id": ids, "curves": [res[k] for k in ids]})
    r = metric.score_per_well(sol, sub, "id", n_jobs=4, details=True)
    f = pd.DataFrame.from_dict(r, orient="index", columns=["PQ", "paired", "missed", "spurious"])
    print(f.round(3)); print(f.mean())
