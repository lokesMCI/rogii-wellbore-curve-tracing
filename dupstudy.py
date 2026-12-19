"""How often is a lower-scored candidate that nearly coincides with a higher-scored one a real second curve?"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import v2select
from data import metric
from v2predict import length

BIG = np.array([[-1e9, -1e9, 1e9, 1e9]])


def well(job):
    directory, key = job
    _, rows = v2select.well_table(job)
    out, i0 = [], 0
    for y, cands in json.loads((Path(directory) / f"{key}.cand.json").read_text()):
        n = len(cands)
        r = rows[i0:i0 + n]
        i0 += n
        p = r[:, 0] * r[:, 1]
        idx = [i for i in np.argsort(-p) if p[i] >= .2 and r[i, 5] > 0 and r[i, 2] >= 60]
        curves = {i: metric._prepare(v2select.arrays(cands[i][2]), BIG) for i in idx}
        for a, j in enumerate(idx):
            best = 0
            for i in idx[:a]:
                if curves[i] is not None and curves[j] is not None:
                    best = max(best, metric._pair_f(curves[i], curves[j]))
            out.append((p[j], best, r[j, 3] >= .5, r[j, 4]))
    return np.array(out).reshape(-1, 4)


if __name__ == "__main__":
    directory, ids = sys.argv[1], Path(sys.argv[2]).read_text().split()
    with ProcessPoolExecutor(4) as pool:
        r = np.concatenate(list(pool.map(well, [(directory, k) for k in ids])))
    np.save(sys.argv[3], r)
    for t in (.5, .6, .7, .8, .9, .95):
        s = (r[:, 1] >= t) & (r[:, 0] >= .4)
        print(f"overlap>={t}: dropped {s.sum()}  were counted {int(r[s, 2].sum())}  were spurious {int((1 - r[s, 2]).sum())}")
    s = r[:, 0] >= .4
    print("selected", s.sum(), "counted", int(r[s, 2].sum()))
