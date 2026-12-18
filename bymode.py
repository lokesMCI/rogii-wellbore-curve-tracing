"""Break a validation scores.csv down by TIFF colour mode and reweight to the test mix."""
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
group = {"1": "bilevel", "P": "palette", "L": "rgb", "RGB": "rgb", "RGBA": "rgb"}
d = pd.read_csv(Path(sys.argv[1]) / "scores.csv", index_col="id")
d["mode"] = [group[Image.open(f"data/train_images_b12/{k}.tif").mode] for k in d.index]
test = Counter(group[Image.open(p).mode] for p in Path("data").glob("test_images_*/*.tif"))
table = d.groupby("mode").mean().round(3)
table["wells"] = d["mode"].value_counts()
table["test share"] = pd.Series(test) / sum(test.values())
print(table)
print("plain mean", round(d["Curve-PQ"].mean(), 4), "test-mix mean", round((table["Curve-PQ"] * table["test share"]).sum(), 4))
