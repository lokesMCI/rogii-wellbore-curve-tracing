"""Score a directory of per-well predictions with the official metric: per scan mode, test-mix weighted, bootstrap CI.

python evaluate.py --pred <dir> [--ids file] [--base <dir>]   (--base adds a paired bootstrap of the difference)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from data import metric
import wells
from prepare import labels

MIX = {"rgb": .624, "bilevel": .192, "palette": .184}


def scores(directory, ids, fresh=False):
    directory = Path(directory)
    cache = directory / "scores.csv"
    if cache.exists() and not fresh:
        frame = pd.read_csv(cache, index_col="id")
        if set(ids) <= set(frame.index):
            return frame.loc[ids]
    sol = pd.DataFrame([labels(key) for key in ids])
    sub = pd.DataFrame({"id": ids, "curves": [(directory / f"{key}.json").read_text() for key in ids]})
    result = metric.score_per_well(sol, sub, "id", n_jobs=4, details=True)
    frame = pd.DataFrame.from_dict(result, orient="index", columns=["Curve-PQ", "paired", "missed", "spurious"])
    frame.to_csv(cache, index_label="id")
    return frame.loc[ids]


def mixed(values, modes):
    """Test-mix weighted mean: mean per scan mode, weighted by the mode shares of the test set."""
    present = [m for m in MIX if (modes == m).any()]
    return sum(MIX[m] * values[modes == m].mean() for m in present) / sum(MIX[m] for m in present)


def bootstrap(values, modes, rounds=2000, seed=0):
    rng = np.random.default_rng(seed)
    index = {m: np.flatnonzero(modes == m) for m in MIX if (modes == m).any()}
    out = []
    for _ in range(rounds):
        pick = np.concatenate([rng.choice(i, len(i)) for i in index.values()])
        out.append(mixed(values[pick], modes[pick]))
    return np.percentile(out, [2.5, 97.5])


def report(directory, ids, brief=False):
    """Print the scores of freshly written predictions (never the cached scores.csv)."""
    frame = scores(directory, ids, fresh=True).copy()
    modes = np.array([wells.meta(k)["mode"] for k in ids])
    frame["mode"] = modes
    table = frame.groupby("mode").mean(numeric_only=True)
    values = frame["Curve-PQ"].to_numpy()
    if brief:
        print("  " + "  ".join(f"{m} {table.loc[m, 'Curve-PQ']:.4f}" for m in table.index),
              f" test-mix {mixed(values, modes):.4f}  missed {mixed(frame['missed'].to_numpy(), modes):.2f}"
              f"  spurious {mixed(frame['spurious'].to_numpy(), modes):.2f}", flush=True)
    else:
        print(table.round(4).to_string())
        print(f"wells {len(ids)}  plain mean {values.mean():.4f}  test-mix {mixed(values, modes):.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred", required=True)
    parser.add_argument("--ids")
    parser.add_argument("--base")
    args = parser.parse_args()
    ids = Path(args.ids).read_text().split() if args.ids else sorted(p.stem for p in Path(args.pred).glob("*.json"))
    frame = scores(args.pred, ids)
    modes = np.array([wells.meta(k)["mode"] for k in ids])
    frame["mode"] = modes
    table = frame.groupby("mode").mean(numeric_only=True)
    table["wells"] = frame.groupby("mode").size()
    print(table.round(4).to_string())
    values = frame["Curve-PQ"].to_numpy()
    low, high = bootstrap(values, modes)
    print(f"wells {len(ids)}  plain mean {values.mean():.4f}  test-mix {mixed(values, modes):.4f}  95% CI [{low:.4f}, {high:.4f}]")
    if args.base:
        delta = values - scores(args.base, ids)["Curve-PQ"].to_numpy()
        low, high = bootstrap(delta, modes)
        print(f"paired difference vs {args.base}: {mixed(delta, modes):+.4f}  95% CI [{low:+.4f}, {high:+.4f}]  wells better {int((delta > 0).sum())} worse {int((delta < 0).sum())}")


if __name__ == "__main__":
    main()
