"""Fetch a reproducible subset from the organizer's public Kaggle datasets."""
import argparse
import csv
import io
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import requests


ROOT = Path("data")
BASE = "https://api.kaggle.com/v1/datasets/download/asimandia/rogii-wellbore-"


def download(item):
    split, name = item
    path = ROOT / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return
    url = BASE + split + "/" + quote(name, safe="")
    temp = path.with_suffix(".partial")
    for attempt in range(4):
        try:
            with requests.get(url, stream=True, timeout=90) as response:
                response.raise_for_status()
                with temp.open("wb") as output:
                    for chunk in response.iter_content(1024 * 1024):
                        output.write(chunk)
                if temp.stat().st_size < 100 or "html" in response.headers.get("content-type", ""):
                    raise ValueError(f"Invalid download {name}")
            temp.replace(path)
            return
        except (requests.RequestException, ValueError):
            if attempt == 3:
                raise RuntimeError(f"Download failed for {name}") from None
            time.sleep(2 ** attempt)


def training(part, limit):
    name = f"train_curves_{part}.csv"
    csv.field_size_limit(100_000_000)
    directory = ROOT / "labels"
    directory.mkdir(exist_ok=True)
    with (ROOT / "train_manifest.csv").open() as manifest:
        ids = [r["id"] for r in csv.DictReader(manifest) if r["part"] == part][:limit]
    missing = {key for key in ids if not (directory / (key + ".csv")).exists()}
    if missing:
        with requests.get(BASE + "train/" + name, stream=True, timeout=120) as response:
            response.raise_for_status()
            response.raw.decode_content = True
            for row in csv.DictReader(io.TextIOWrapper(response.raw, encoding="utf-8")):
                key = row["id"]
                if key in missing:
                    path = directory / (key + ".csv")
                    with path.open("w") as file:
                        writer = csv.DictWriter(file, fieldnames=["id", "curves", "zone"])
                        writer.writeheader()
                        writer.writerow(row)
                    missing.remove(key)
                if not missing:
                    break
        if missing:
            raise ValueError(f"Missing labels in {name}")
    return [("train", f"train_images_{part}/{key}.tif") for key in ids]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=["test"] + [f"b{i:02}" for i in range(1, 13)])
    parser.add_argument("limit", nargs="?", default=1000, type=int)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    for item in [("test", "metric.py"), ("test", "sample_submission.csv"), ("train", "train_manifest.csv")]:
        download(item)
    if args.part == "test":
        with (ROOT / "sample_submission.csv").open() as file:
            ids = [r["id"] for r in csv.DictReader(file)]
        files = [("test", f"test_images_{i // 500 + 1:02}/{key}.tif") for i, key in enumerate(ids[:args.limit])]
    else:
        files = training(args.part, args.limit)
    with ThreadPoolExecutor(args.workers) as pool:
        for i, _ in enumerate(pool.map(download, files), 1):
            if i % 25 == 0 or i == len(files):
                print(f"{args.part} {i}/{len(files)}", flush=True)


if __name__ == "__main__":
    main()
