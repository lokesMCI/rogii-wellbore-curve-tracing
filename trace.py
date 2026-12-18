"""Build distinct polylines from ink-specific curve probabilities."""
from dataclasses import dataclass

import cv2
import numpy as np

cv2.setNumThreads(1)


@dataclass
class Stroke:
    points: np.ndarray
    strength: float


def centerline(ys, xs, values):
    # Preserve both ends of steep excursions. A row mean alone flattens sharp peaks.
    y, first = np.unique(ys, return_index=True)
    weight = np.add.reduceat(values.astype(float), first)
    x = np.add.reduceat(xs * values.astype(float), first) / weight
    left = np.minimum.reduceat(xs, first)
    right = np.maximum.reduceat(xs, first)
    wide = (right - left) > 5
    increasing = np.gradient(x) >= 0
    start = np.where(increasing, left + 1, right - 1)
    end = np.where(increasing, right - 1, left + 1)
    positions = np.cumsum(wide) + np.arange(len(y))
    points = np.empty((len(y) + wide.sum(), 2), np.float32)
    points[positions, 0] = np.where(wide, end, x)
    points[positions, 1] = y
    points[positions[wide] - 1, 0] = start[wide]
    points[positions[wide] - 1, 1] = y[wide]
    return points


def strokes(plane, threshold):
    support = cv2.compare(plane, threshold, cv2.CMP_GE)
    linked = cv2.morphologyEx(support, cv2.MORPH_CLOSE, np.ones((7, 3), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(linked)
    for label in np.flatnonzero(stats[:, 3] >= 12):
        if label == 0:
            continue
        x, y, w, h, _ = stats[label]
        region = np.s_[y:y+h, x:x+w]
        yy, xx = np.nonzero((labels[region] == label) & (support[region] != 0))
        if not len(yy) or yy[-1] - yy[0] < 8:
            continue
        values = plane[region][yy, xx]
        points = centerline(yy + y, xx + x, values)
        yield Stroke(points, float(values.mean()))


def link(parts, max_gap):
    tracks = []
    for part in sorted(parts, key=lambda p: p.points[0, 1]):
        x, y = part.points[0]
        cost = np.inf
        best = None
        for track in tracks:
            last_x, last_y = track[-1].points[-1]
            gap = y - last_y
            distance = abs(x - last_x)
            if 0 < gap <= max_gap and distance < 16 + .9 * gap:
                if distance + .4 * gap < cost:
                    cost, best = distance + .4 * gap, track
        if best is None:
            tracks.append([part])
        else:
            best.append(part)
    return tracks


def decode(probs, height, width, threshold=85, min_fraction=.23, max_gap=105, mono=False):
    curves = []
    planes = probs[:1] if mono else probs[1:]
    for plane in planes:
        for track in link(strokes(plane, threshold), max_gap):
            mass = sum(len(p.points) * p.strength for p in track)
            if mass < min_fraction * min(800, height / 2) * 190:
                continue
            curve = []
            for part in track:
                points = cv2.approxPolyDP(part.points, .65, False).reshape(-1, 2)
                points = np.minimum(np.rint(points * 2 + .5).astype(int), [width - 1, height - 1])
                if curve and points[0, 1] - curve[-1][1] > 36:
                    curve.append(None)
                curve.extend(points.tolist())
            if len(curve) >= 2:
                curves.append(curve)
    return curves


def pack(windows):
    # Match independently per window. Reuse curve slots with explicit pen lifts.
    slots = []
    for y, predictions in windows:
        if len(predictions) > 300:
            raise ValueError("Too many traces in a single window")
        predictions = sorted(predictions, key=lambda c: next(p[0] for p in c if p is not None))
        for i, curve in enumerate(predictions):
            if len(slots) <= i:
                slots.append([])
            if slots[i]:
                slots[i].append(None)
            slots[i].extend(None if p is None else [int(p[0]), int(p[1]) + y] for p in curve)
    return slots
