"""Half-resolution window cache shared by training, validation and test (WP1).

Every well is stored as lossless PNG chunks of 512 half-resolution rows. get_window is the only
function that turns a well into network input; it pads with white and reports which pixels are real.
"""
import argparse
import csv
import hashlib
import json
import random
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
cv2.setNumThreads(1)
csv.field_size_limit(1_000_000_000)
DATA = Path("data")
CACHE = Path("cache")
BASE = "https://api.kaggle.com/v1/datasets/download/asimandia/rogii-wellbore-"
CHUNK = 512          # half-resolution rows per chunk
MARGIN = 1728        # native rows kept around the annotated depth range
GROUP = {"1": "bilevel", "P": "palette"}
_META = {}


def meta(well):
    if well not in _META:
        _META[well] = json.loads((CACHE / well / "meta.json").read_text())
    return _META[well]


def get_window(well, top, left, width, rows):
    """Half-resolution RGB of native rows [top, top+rows) and columns [left, left+width), white outside
    the scan. top, left, width and rows are native pixels and must be even. Returns (image, valid_pixels)."""
    m = meta(well)
    h, w = rows // 2, width // 2
    out = np.full((h, w, 3), 255, np.uint8)
    valid = np.zeros((h, w), bool)
    y0, x0 = top // 2 - m["top"] // 2, left // 2
    ya, yb = max(y0, 0), min(y0 + h, m["rows"])
    xa, xb = max(x0, 0), min(x0 + w, m["cols"])
    if ya >= yb or xa >= xb:
        return out, valid
    for k in range(ya // CHUNK, (yb - 1) // CHUNK + 1):
        chunk = cv2.imread(str(CACHE / well / f"{k}.png"), cv2.IMREAD_COLOR)
        a, b = max(ya, k * CHUNK), min(yb, (k + 1) * CHUNK)
        out[a - y0:b - y0, xa - x0:xb - x0] = chunk[a - k * CHUNK:b - k * CHUNK, xa:xb, ::-1]
    # rows and columns beyond the real scan (only the odd-size remainder is padded inside the cache)
    real_h, real_w = (m["height"] + 1) // 2 - m["top"] // 2, (m["width"] + 1) // 2
    valid[ya - y0:min(yb, real_h) - y0, xa - x0:min(xb, real_w) - x0] = True
    return out, valid


def halve(rgb):
    h, w = rgb.shape[:2]
    if h % 2 or w % 2:
        rgb = cv2.copyMakeBorder(rgb, 0, h % 2, 0, w % 2, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    return cv2.resize(rgb, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)


def synthetic(image, seed):
    """Imitate the bilevel and palette scans of the test set, at native resolution."""
    rng = random.Random(seed)
    kind = rng.random()
    if kind < .4:
        grey = np.asarray(image.convert("L"))
        level = cv2.threshold(grey[::4, ::4].copy(), 0, 255, cv2.THRESH_OTSU)[0] + rng.uniform(-30, 30)
        return Image.fromarray(((grey > level) * 255).astype(np.uint8)), "bilevel"
    if kind < .55:
        return image.convert("1"), "bilevel"
    dither = rng.choice([Image.Dither.NONE, Image.Dither.FLOYDSTEINBERG])
    return image.convert("RGB").quantize(rng.randint(2, 16), dither=dither), "palette"


def write(name, image, top, bottom, mode, source):
    folder = CACHE / name
    temp = CACHE / (name + ".tmp")
    temp.mkdir(parents=True, exist_ok=True)
    width, height = image.size
    half = halve(np.asarray(image.crop((0, top, width, bottom)).convert("RGB")))
    for k in range(0, len(half), CHUNK):
        cv2.imwrite(str(temp / f"{k // CHUNK}.png"), half[k:k + CHUNK, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 4])
    info = {"width": width, "height": height, "mode": mode, "source": source, "top": top,
            "rows": len(half), "cols": half.shape[1]}
    (temp / "meta.json").write_text(json.dumps(info))
    temp.rename(folder)


def fetch(split, name, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial")
    for attempt in range(5):
        code = subprocess.run(["curl", "-sfL", "--max-time", "900", "-o", str(temp), BASE + split + "/" + name.replace("/", "%2F")]).returncode
        if code == 0 and temp.stat().st_size > 100:
            temp.replace(path)
            return
        time.sleep(2 ** attempt)
    raise RuntimeError(f"download failed {name}")


def build(job):
    """Cache one well. Training scans are fetched if absent and the raw TIFF is removed afterwards."""
    key, folder, keep = job
    if (CACHE / key / "meta.json").exists():
        return key, "cached"
    path = DATA / folder / f"{key}.tif"
    split = "test" if folder.startswith("test") else "train"
    if not path.exists():
        fetch(split, f"{folder}/{key}.tif", path)
    with Image.open(path) as image:
        width, height = image.size
        mode = GROUP.get(image.mode, "rgb")
        top, bottom = 0, height
        if not keep:
            with (DATA / "labels" / f"{key}.csv").open() as file:
                row = next(csv.DictReader(file))
            ys = [p[1] for c in json.loads(row["curves"]) for p in c if p is not None]
            if not ys:
                path.unlink()
                return key, "no curves"
            top = int(max(0, (min(ys) - MARGIN) // 1024 * 1024))
            bottom = int(min(height, max(ys) + MARGIN))
        image.load()
        seed = int(hashlib.md5(key.encode()).hexdigest(), 16)
        if not keep and mode == "rgb" and seed % 4 == 0:
            copy, kind = synthetic(image, seed)
            write(key + "~s", copy, top, bottom, kind, key)
        write(key, image, top, bottom, mode, key)
    if not keep:
        path.unlink()
    return key, mode


def labels(part, ids):
    folder = DATA / "labels"
    folder.mkdir(exist_ok=True)
    missing = {k for k in ids if not (folder / f"{k}.csv").exists()}
    if not missing:
        return
    table = DATA / f"train_curves_{part}.csv"
    fetch("train", table.name, table)
    with table.open() as file:
        for row in csv.DictReader(file):
            if row["id"] in missing:
                with (folder / f"{row['id']}.csv").open("w") as out:
                    writer = csv.DictWriter(out, fieldnames=["id", "curves", "zone"])
                    writer.writeheader()
                    writer.writerow({k: row[k] for k in ("id", "curves", "zone")})
    table.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parts", nargs="*", default=[f"b{i:02}" for i in range(1, 13)] + ["test"])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--all-validation", action="store_true", help="fetch every b12 well, not only those on disk")
    args = parser.parse_args()
    with (DATA / "train_manifest.csv").open() as file:
        manifest = list(csv.DictReader(file))
    jobs = []
    for part in args.parts:
        if part == "test":
            for folder in ("test_images_01", "test_images_02"):
                jobs += [(p.stem, folder, True) for p in sorted((DATA / folder).glob("*.tif"))]
            continue
        ids = [r["id"] for r in manifest if r["part"] == part]
        if part == "b12" and not args.all_validation:  # validation: full height, raw kept
            ids = [k for k in ids if (DATA / "train_images_b12" / f"{k}.tif").exists()]
        labels(part, ids)
        jobs += [(k, f"train_images_{part}", part == "b12") for k in ids]
        print(part, len(ids), "wells", flush=True)
    done, start = 0, time.monotonic()
    with ProcessPoolExecutor(args.workers) as pool:
        futures = {pool.submit(build, j): j for j in jobs}
        for future in as_completed(futures):
            done += 1
            try:
                key, state = future.result()
            except Exception as error:
                key, state = futures[future][0], f"FAILED {error!r}"
                print(key, state, flush=True)
            if done % 50 == 0:
                print(done, len(jobs), f"{time.monotonic() - start:.0f}s", flush=True)
    print("done", done, flush=True)


if __name__ == "__main__":
    main()
