"""Probe TIFF headers of wells not yet downloaded and fetch the bilevel and palette ones with their labels."""
import csv
import io
import json
import struct
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import requests

from fetch import BASE, ROOT, download

csv.field_size_limit(100_000_000)
session = requests.Session()


def resolve(url):
    for attempt in range(9):
        try:
            r = requests.get(url, allow_redirects=False, timeout=60)
            if r.status_code == 302:
                return r.headers["location"]
        except requests.RequestException:
            pass
        time.sleep(min(60, 2 ** attempt))
    raise RuntimeError(url)


def piece(url, start, size):
    for attempt in range(6):
        try:
            r = requests.get(url, headers={"Range": f"bytes={start}-{start + size - 1}"}, timeout=60)
            if r.status_code == 206:
                return r.content
        except requests.RequestException:
            pass
        time.sleep(2 ** attempt)
    raise RuntimeError(url)


def probe(item):
    try:
        return examine(item)
    except (RuntimeError, struct.error):
        return item[1], item[0], "?"


def examine(item):
    part, key = item
    url = resolve(BASE + "train/" + quote(f"train_images_{part}/{key}.tif", safe=""))
    head = piece(url, 0, 8)
    order = "<" if head[:2] == b"II" else ">"
    offset = struct.unpack(order + "I", head[4:8])[0]
    ifd = piece(url, offset, 2 + 12 * 40)
    tags = {}
    for i in range(min(struct.unpack(order + "H", ifd[:2])[0], 40)):
        tag, kind, count = struct.unpack(order + "HHI", ifd[2 + 12 * i: 10 + 12 * i])
        if kind == 3 and count == 1:
            tags[tag] = struct.unpack(order + "H", ifd[10 + 12 * i: 12 + 12 * i])[0]
    bits, photo = tags.get(258, 1), tags.get(262)
    return key, part, "P" if photo == 3 else "1" if bits == 1 and photo in (0, 1) else "RGB" if photo == 2 else "L"


def main():
    parts = sys.argv[1:]
    cache = Path("probed.json")
    known = json.loads(cache.read_text()) if cache.exists() else {}
    with (ROOT / "train_manifest.csv").open() as manifest:
        items = [(r["part"], r["id"]) for r in csv.DictReader(manifest) if r["part"] in parts]
    items.sort(key=lambda i: parts.index(i[0]))
    items = [i for i in items if i[1] not in known and not (ROOT / f"train_images_{i[0]}/{i[1]}.tif").exists()]
    with ThreadPoolExecutor(6) as pool:
        for n, (key, part, mode) in enumerate(pool.map(probe, items), 1):
            if mode != "?":
                known[key] = [part, mode]
            if n % 100 == 0 or n == len(items):
                cache.write_text(json.dumps(known))
                print("probed", n, len(items), flush=True)
    print(Counter(tuple(v) for v in known.values()))
    wanted = {k: v[0] for k, v in known.items() if v[1] in ("1", "P") and v[0] in parts}
    (ROOT / "labels").mkdir(exist_ok=True)
    for part in parts:
        missing = {k for k, p in wanted.items() if p == part and not (ROOT / "labels" / f"{k}.csv").exists()}
        if not missing:
            continue
        local = ROOT / f"train_curves_{part}.csv"
        subprocess.run(["curl", "-sL", "--retry", "8", "--retry-all-errors", "-C", "-", "-o", str(local),
                        BASE + f"train/train_curves_{part}.csv"], check=True)
        with local.open(encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                if row["id"] in missing:
                    with (ROOT / "labels" / f"{row['id']}.csv").open("w") as file:
                        writer = csv.DictWriter(file, fieldnames=["id", "curves", "zone"])
                        writer.writeheader()
                        writer.writerow(row)
        local.unlink()
        print("labels", part, flush=True)
    files = [("train", f"train_images_{p}/{k}.tif") for k, p in wanted.items()]
    with ThreadPoolExecutor(4) as pool:
        for n, _ in enumerate(pool.map(download, files), 1):
            if n % 50 == 0 or n == len(files):
                print("fetched", n, len(files), flush=True)


if __name__ == "__main__":
    main()
