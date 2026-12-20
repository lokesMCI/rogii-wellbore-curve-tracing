"""Slope-dependent shifts fitted on horizontal run endpoints. Coordinates are window-local."""
import importlib
import os
import numpy as np
os.environ.update(CK="a100", DEPTH="3", SHIFT="1")
import kit
import production as p

if (p.CK, p.DEPTH, p.SHIFT) != ("a100", 3, True):
    importlib.reload(p)
kit.pack = p.fpack

MODELS = {
    0: [[-0.48, 0.11], [-1.02, 1.06], [-1.18, 1.92], [-1.0, 2.11], [-1.02, 1.8], [-0.88, -0.5], [-1.46, 0.92], [-1.72, 2.1], [-1.64, 2.1], [-1.64, 1.88], [-0.8, -0.11], [-1.12, 1.84], [-1.22, 2.5], [-1.26, 2.39], [-1.32, 2.19], [-0.82, 0.33], [-0.96, 2.0], [-0.92, 3.14], [-1.02, 3.06], [-1.16, 2.6], [-0.76, -0.32], [-0.96, 1.58], [-0.7, 3.15], [-0.62, 3.33], [-0.76, 2.19]],
    1: [[-0.46, 0.11], [-1.0, 1.05], [-1.16, 1.9], [-0.98, 2.08], [-1.0, 1.77], [-0.86, -0.48], [-1.44, 0.9], [-1.72, 2.1], [-1.64, 2.11], [-1.6, 1.82], [-0.78, -0.11], [-1.1, 1.84], [-1.22, 2.49], [-1.24, 2.37], [-1.3, 2.17], [-0.8, 0.3], [-0.96, 2.01], [-0.92, 3.15], [-1.02, 3.08], [-1.16, 2.56], [-0.76, -0.32], [-0.98, 1.58], [-0.7, 3.15], [-0.62, 3.32], [-0.76, 2.2]],
    2: [[-0.46, 0.11], [-0.98, 1.05], [-1.14, 1.9], [-0.94, 2.11], [-0.98, 1.78], [-0.84, -0.48], [-1.42, 0.9], [-1.7, 2.08], [-1.62, 2.13], [-1.62, 1.82], [-0.78, -0.14], [-1.08, 1.86], [-1.2, 2.49], [-1.24, 2.36], [-1.3, 2.16], [-0.78, 0.26], [-0.94, 2.0], [-0.9, 3.15], [-1.02, 3.08], [-1.14, 2.56], [-0.76, -0.34], [-0.96, 1.58], [-0.68, 3.16], [-0.6, 3.33], [-0.74, 2.2]],
    3: [[-0.46, 0.11], [-0.98, 1.06], [-1.16, 1.9], [-0.98, 2.1], [-1.0, 1.78], [-0.84, -0.48], [-1.42, 0.92], [-1.72, 2.1], [-1.66, 2.14], [-1.62, 1.88], [-0.78, -0.08], [-1.1, 1.89], [-1.22, 2.5], [-1.24, 2.37], [-1.3, 2.19], [-0.78, 0.34], [-0.94, 2.06], [-0.92, 3.16], [-1.02, 3.08], [-1.14, 2.6], [-0.72, -0.32], [-0.94, 1.6], [-0.68, 3.18], [-0.62, 3.34], [-0.76, 2.22]],
    4: [[-0.48, 0.11], [-1.0, 1.05], [-1.14, 1.9], [-0.98, 2.1], [-1.02, 1.8], [-0.9, -0.48], [-1.44, 0.93], [-1.72, 2.11], [-1.64, 2.11], [-1.64, 1.86], [-0.82, -0.09], [-1.1, 1.86], [-1.2, 2.5], [-1.24, 2.37], [-1.3, 2.19], [-0.82, 0.36], [-1.0, 2.06], [-0.92, 3.16], [-1.04, 3.09], [-1.16, 2.61], [-0.76, -0.32], [-1.02, 1.65], [-0.7, 3.18], [-0.62, 3.34], [-0.76, 2.25]],
    'all': [[-0.46, 0.11], [-1.0, 1.05], [-1.16, 1.9], [-0.98, 2.1], [-1.0, 1.78], [-0.86, -0.48], [-1.44, 0.92], [-1.72, 2.1], [-1.64, 2.11], [-1.62, 1.84], [-0.8, -0.11], [-1.1, 1.86], [-1.22, 2.5], [-1.24, 2.37], [-1.3, 2.17], [-0.8, 0.32], [-0.96, 2.03], [-0.92, 3.15], [-1.02, 3.08], [-1.14, 2.6], [-0.74, -0.32], [-0.98, 1.59], [-0.68, 3.16], [-0.62, 3.33], [-0.76, 2.22]],
}


def bucket(outer, across):
    # Signed distances to neighboring rows in units of this horizontal span.
    cuts = [0, .25, .5, .75]
    return 5 * np.searchsorted(cuts, outer) + np.searchsorted(cuts, across)


def adjust(curve, table):
    points = np.asarray([pt if pt is not None else [np.nan, np.nan] for pt in curve], float)
    if len(points) < 4:
        return curve
    x, y = points.T
    # Only shift isolated pairs with valid neighbors on both sides.
    start = np.flatnonzero((y[:-3] < y[1:-2]) & (y[1:-2] == y[2:-1]) &
                           (y[2:-1] < y[3:]) & (x[1:-2] != x[2:-1]) &
                           (y[1:-2] > 0) & (y[1:-2] < kit.WINDOW)) + 1
    if not len(start):
        return curve
    idx = np.concatenate([start, start+1])
    direction = np.concatenate([-np.ones_like(start), np.ones_like(start)])
    run = x[idx-direction] - x[idx]
    outer = (x[idx+direction]-x[idx])/run
    across = (x[idx-2*direction]-x[idx])/run
    dx, dy = table[bucket(outer, across)].T
    x[idx] = np.maximum(x[idx] + np.sign(run)*dx, 0).round(2)
    y[idx] = np.clip(y[idx] + direction*dy, .01, kit.WINDOW-.01).round(2)
    result = points.tolist()
    for j in np.flatnonzero(np.isnan(y)):
        result[j] = None
    return result


def correct(windows, table):
    return [(y, [adjust(curve, table) for curve in curves]) for y, curves in windows]


def select(key):
    table = np.asarray(MODELS[kit.FOLDS.get(key, "all")], float)
    return correct(p.select(key), table)
