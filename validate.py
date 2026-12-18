"""Run the organizer's Curve-PQ on cached, depth-stratified validation windows."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from data import metric
from prepare import labels
from trace import decode, pack


def evaluate(folder, decoder=decode, **config):
    files = defaultdict(list)
    for file in Path(folder).glob("*.npz"):
        key, y = file.stem.split("_")
        files[key].append((int(y), file))
    if not files:
        raise ValueError("No cached windows found")
    solution, submission = [], []
    for key in sorted(files):
        row = labels(key)
        zone, predictions = [], []
        for y, file in sorted(files[key]):
            with np.load(file) as arrays:
                h, w = int(arrays["h"]), int(arrays["w"])
                curves = decoder(arrays["probs"], h, w, **config)
            predictions.append((y, curves))
            for x0, y0, x1, y1 in json.loads(row["zone"]):
                top, bottom = max(y, y0), min(y + h, y1)
                if top < bottom:
                    zone.append([x0, top, x1, bottom])
        if not zone:
            continue
        row["zone"] = json.dumps(zone)
        solution.append(row)
        submission.append({"id": key, "curves": json.dumps(pack(predictions))})
    result = metric.score_per_well(pd.DataFrame(solution), pd.DataFrame(submission),
                                   "id", details=True, n_jobs=2)
    return {k: list(map(float, v)) for k, v in result.items() if v is not None}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder")
    parser.add_argument("--threshold", type=int, default=85)
    parser.add_argument("--min-fraction", type=float, default=.23)
    parser.add_argument("--max-gap", type=int, default=105)
    parser.add_argument("--mono", action="store_true")
    results = evaluate(**vars(parser.parse_args()))
    print("well Curve-PQ matched missed spurious")
    for key, values in results.items():
        print(key, *np.round(values, 4))
    print("mean", *np.mean(list(results.values()), axis=0).round(5))
