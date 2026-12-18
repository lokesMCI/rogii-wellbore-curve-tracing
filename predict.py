"""Resumable full-well inference and streaming submission validation."""
import argparse
import csv
import hashlib
import io
import json
import time
import zipfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

import pandas as pd

from data import metric
from bundles import roi
from expert import bundles, load_expert
from inference import load_model, predict, windows
from prepare import labels
import os
from trace import pack
if os.environ.get('DECODER') == 'dashlink':
    from dashlink import decode
else:
    from trace import decode


def decode_batch(batch, maps, config):
    result = []
    for (y, h, w), probs in zip(batch, maps):
        cropped = probs[:, :(h + 1) // 2, :(w + 1) // 2]
        result.append((y, decode(cropped, h, w, **config)))
    return result


def read_scan(path):
    return list(windows(path))


def infer(model, scan, executor, config, expert=None):
    outputs = []
    pending = deque()
    batch_size = max(1, min(6, 5000 // scan[0][3].shape[1]))
    for start in range(0, len(scan), batch_size):
        batch = scan[start:start + batch_size]
        maps = predict(model, [entry[3] for entry in batch])
        pending.append(executor.submit(decode_batch, [entry[:3] for entry in batch], maps, config))
        if len(pending) >= 5:
            outputs.extend(pending.popleft().result())
    for future in pending:
        outputs.extend(future.result())
    if expert is not None:
        specialized = bundles(expert, scan)
        x0, x1 = roi(scan[0][2])
        for y, traces in outputs:
            if y in specialized:
                traces[:] = [c for c in traces if not x0 <= median(p[0] for p in c if p) <= x1]
                traces.extend(specialized[y])
    return pack(outputs)


def validate_cell(key, cell):
    curves = metric._parse_curves(cell, metric.ParticipantVisibleError, key)
    return len(curves)


def create_submission(directory, ids):
    if len(ids) != 1000 or len(set(ids)) != 1000:
        raise ValueError("Expected 1,000 distinct sample IDs")
    tmp = directory / "submission.tmp"
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as archive:
        with archive.open("submission.csv", "w") as raw, io.TextIOWrapper(raw, newline="") as output:
            writer = csv.writer(output)
            writer.writerow(["id", "curves"])
            for key in ids:
                cell = (directory / f"{key}.json").read_text()
                writer.writerow([key, cell])
    with zipfile.ZipFile(tmp) as archive, archive.open("submission.csv") as raw:
        reader = csv.DictReader(io.TextIOWrapper(raw, newline=""))
        if reader.fieldnames != ["id", "curves"]:
            raise ValueError("Invalid CSV header")
        empty = 0
        for key, row in zip(ids, reader, strict=True):
            if row["id"] != key:
                raise ValueError("Sample submission ID mismatch")
            empty += validate_cell(key, row["curves"]) == 0
    tmp.replace(directory / "submission.csv.zip")
    print(f"Verified {len(ids)} wells, {empty} empty")


def evaluate(directory, ids):
    sol = pd.DataFrame([labels(key) for key in ids])
    sub = pd.DataFrame({"id": ids, "curves": [(directory / f"{key}.json").read_text() for key in ids]})
    result = metric.score_per_well(sol, sub, "id", n_jobs=2, details=True)
    frame = pd.DataFrame.from_dict(result, orient="index", columns=["Curve-PQ", "paired", "missed", "spurious"])
    frame.to_csv(directory / "scores.csv", index_label="id")
    print(frame.round(4))
    print("mean", frame.mean())


def run(weights, directory, test, count, offset, expert, **config):
    directory = Path(directory)
    directory.mkdir(exist_ok=True)
    if test:
        with Path("data/sample_submission.csv").open() as file:
            ids = [r["id"] for r in csv.DictReader(file)]
        paths = {p.stem: p for p in Path("data").glob("test_images_*/*.tif")}
    else:
        paths = {p.stem: p for p in Path("data/train_images_b12").glob("*.tif")}
        ids = sorted(paths)
    selected = ids[offset:][:count]
    signature = dict(config, test=test)
    sources = [weights, "trace.py", "dashlink.py", "network.py", "inference.py", "predict.py"]
    if expert:
        sources.extend([expert, "expert.py", "bundles.py"])
    for name in sources:
        signature[str(name)] = hashlib.sha256(Path(name).read_bytes()).hexdigest()
    metadata = directory / "settings.json"
    if metadata.exists() and json.loads(metadata.read_text()) != signature:
        raise ValueError("Use a new output directory for different weights, code or options")
    metadata.write_text(json.dumps(signature, indent=2))
    todo = [key for key in selected if not (directory / f"{key}.json").exists()]
    if todo:
        model = load_model(weights)
        specialist = load_expert(expert, next(model.parameters()).device) if expert else None
        start = time.monotonic()
        with ThreadPoolExecutor(2) as readers, ThreadPoolExecutor(3) as decoders:
            queue = deque(readers.submit(read_scan, paths[key]) for key in todo[:2])
            for i, key in enumerate(todo):
                scan = queue.popleft().result()
                if i + 2 < len(todo):
                    queue.append(readers.submit(read_scan, paths[todo[i+2]]))
                curves = infer(model, scan, decoders, config, specialist)
                cell = json.dumps(curves, separators=(",", ":"), allow_nan=False)
                validate_cell(key, cell)
                tmp = directory / (key + ".tmp")
                tmp.write_text(cell)
                tmp.replace(directory / (key + ".json"))
                print(f"{i+1}/{len(todo)} {key} {len(scan)} windows {len(curves)} slots "
                      f"{time.monotonic()-start:.1f}s", flush=True)
                del scan
    if not test:
        evaluate(directory, selected)
    elif len(selected) == len(ids):
        create_submission(directory, ids)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights")
    parser.add_argument("directory")
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--expert")
    parser.add_argument("--count", type=int)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--threshold", type=int, default=85)
    parser.add_argument("--min-fraction", type=float, default=.23)
    parser.add_argument("--max-gap", type=int, default=105)
    parser.add_argument("--mono", action="store_true")
    run(**vars(parser.parse_args()))
