"""Simplify predicted polylines to shrink a submission; rescore when run on a validation directory."""
import json
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np

from prepare import segments


def slim(curves, eps):
    out = []
    for curve in curves:
        new = []
        for seg in segments(curve):
            pts = cv2.approxPolyDP(np.ascontiguousarray(seg, dtype=np.float32), eps, False).reshape(-1, 2)
            if new:
                new.append(None)
            new.extend(np.rint(pts).astype(int).tolist())
        if new:
            out.append(new)
    return out


if __name__ == "__main__":
    source, target, eps = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3])
    target.mkdir(exist_ok=True)
    total = [0, 0]
    for path in sorted(source.glob("*.json")):
        curves = json.loads(path.read_text())
        if not isinstance(curves, list):
            continue
        new = slim(curves, eps)
        total[0] += sum(len(c) for c in curves)
        total[1] += sum(len(c) for c in new)
        (target / path.name).write_text(json.dumps(new, separators=(",", ":")))
    print("points", total)
    ids = sorted(p.stem for p in target.glob("*.json"))
    if "--test" in sys.argv:
        from predict import create_submission
        import csv
        with open("data/sample_submission.csv") as file:
            create_submission(target, [r["id"] for r in csv.DictReader(file)])
    else:
        from predict import evaluate
        evaluate(target, ids)
