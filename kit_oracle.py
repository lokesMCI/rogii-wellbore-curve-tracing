
import sys, numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy.optimize import linear_sum_assignment
import kit
ck = sys.argv[1]
def one(key):
    cands = kit.candidates(key, ck); out = []
    for (y, cs), (_, F) in zip(cands, kit.truth_f(key, ck)):
        keep = []
        if F.size:
            r, c = linear_sum_assignment(-F)
            keep = [cs[i][2] for i, j in zip(r, c) if F[i, j] >= .5]
        out.append((y, keep))
    kit.write("pred_oracle_" + ck, key, out)
    kit.write("pred_base_" + ck, key, kit.baseline(key, float(sys.argv[2]), 60, ck))
if __name__ == "__main__":
    with ProcessPoolExecutor(5) as pool: list(pool.map(one, kit.WELLS))
    print("ORACLE (uses labels)"); kit.score("pred_oracle_" + ck)
    print("baseline", sys.argv[2]); kit.score("pred_base_" + ck)

