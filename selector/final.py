import numpy as np, kit
import target_tiebreak as t
import stroke_geometry as g
fit = t.fit
def select(key):
    return g.correct(t.select(key), np.asarray(g.MODELS[kit.FOLDS.get(key, "all")], float))
