"""CPU row-run decoder for individual well-log windows."""
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment


def _visual(rgb):
    red, green, blue = cv2.split(rgb)
    high = cv2.max(cv2.max(red, green), blue)
    low = cv2.min(cv2.min(red, green), blue)
    chroma = cv2.subtract(high, low)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    dark = cv2.subtract(125, gray)
    grid = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((141, 1), np.uint8))
    if rgb.shape[1] > 101:
        lines = cv2.morphologyEx(dark, cv2.MORPH_OPEN, np.ones((1, 101), np.uint8))
        dark[lines > 12] = 0
    if np.count_nonzero(np.diff(grid.max(axis=0) > 12)) > 6 and len(rgb) > 141:
        dark[grid > 12] = 0
    score = np.maximum(chroma / np.float32(80), dark / np.float32(100))
    # Exclude filled panels and dense halftone patterns.
    ink = (score >= .3).astype(np.float32)
    density = cv2.boxFilter(ink, -1, (77, 41))
    texture = cv2.boxFilter(np.abs(np.diff(ink, axis=1, prepend=ink[:, :1])), -1, (75, 35))
    crowded = (density > .48) | (texture > .16)
    score[cv2.dilate(crowded.astype(np.uint8), np.ones((5, 49), np.uint8)) > 0] = 0
    return np.minimum(score, 1)


def _runs(rgb, prob):
    """Return intervals with weighted centers, peak probabilities and ink color."""
    h, w = prob.shape
    mask = prob >= .30
    if mask.all():
        return [[] for _ in range(h)]
    edges = np.flatnonzero(np.diff(np.pad(mask, ((0, 0), (1, 1)))))
    y, left = np.divmod(edges[::2], w + 1)
    right = edges[1::2] % (w + 1) - 1
    pixels = np.flatnonzero(mask)
    weights = prob.ravel()[pixels]
    widths = right - left + 1
    starts = np.cumsum(widths) - widths
    mass = np.add.reduceat(weights, starts)
    center = np.add.reduceat(weights * (pixels % w), starts) / mass
    peak = np.maximum.reduceat(weights, starts)
    red, green, blue = rgb[y, np.rint(center).astype(int)].astype(np.int16).T
    # Channel differences separate ink color from grayscale grid intensity.
    rows = [[] for _ in range(h)]
    for row, *run in zip(y.tolist(), center.tolist(), left.tolist(), right.tolist(),
                         peak.tolist(), (red - green).tolist(), (blue - green).tolist()):
        rows[row].append(run)
    return rows


class _Track:
    def __init__(self, y, run):
        self.path = []
        self.velocity = self.clean = self.peak = 0
        self.u, self.v = run[-2:]
        self.add(y, run)

    def add(self, y, run, shared=False):
        x, left, right, peak, u, v = run
        if shared:
            # Keep the incoming slope and ink estimate until the paths split.
            x = max(left, min(right, self.x + self.velocity))
        else:
            if self.path:
                x0, y0, _, _ = self.path[-min(len(self.path), 8)]
                self.velocity = max(-6, min(6, (x - x0) / (y - y0)))
            self.u = .85 * self.u + .15 * u
            self.v = .85 * self.v + .15 * v
            self.clean += 1
            self.peak = max(self.peak, peak)
        self.x, self.left, self.right, self.y = x, left, right, y
        self.path.append((x, y, x, x) if shared else (x, y, left, right))

    def cost(self, y, run):
        x, left, right, peak, u, v = run
        gap = y - self.y - 1
        separation = max(0, left - self.right, self.left - right)
        if separation > 14 + gap:
            return 100
        error = abs(x - self.x - self.velocity * min(gap + 1, 4))
        scale = 4 + .5 * (right - left + self.right - self.left + gap)
        color = min(1.35, (abs(self.u - u) + abs(self.v - v)) / 140)
        return (separation / (5 + .5 * gap) + min(1.3, error / scale)
                + color + gap * .075 + .2 * (1 - peak))


def _link(rows):
    active, finished = [], []
    for y, runs in enumerate(rows):
        if not runs:
            continue
        # Bound the assignment problem on rows containing text or grid noise.
        if len(runs) > 32:
            runs = sorted(runs, key=lambda r: (r[3], r[2] - r[1]), reverse=True)[:32]
        live = []
        for track in active:
            # Keep the first short dash alive across a 12-row break.
            max_step = min(41, len(track.path) + 10) if len(track.path) >= 3 else 4
            if y - track.y <= max_step:
                live.append(track)
            else:
                finished.append(track)
        groups = [[] for run in runs]
        if live:
            # Dummy columns let each track wait for a better continuation.
            costs = np.array([[track.cost(y, run) for run in runs] + [4.] * len(live)
                              for track in live])
            _, choices = linear_sum_assignment(costs)
            for i, j in enumerate(choices):
                track = live[i]
                if j < len(runs):
                    groups[j].append(track)
                elif track.clean >= 8 and y == track.y + 1:
                    closest = costs[i, :len(runs)].argmin()
                    if costs[i, closest] < 3.4:
                        groups[closest].append(track)
        for run, group in zip(runs, groups):
            if not group:
                live.append(_Track(y, run))
            for track in group:
                track.add(y, run, shared=len(group) > 1)
        if len(live) > 64:
            live.sort(key=lambda t: (t.y, t.clean), reverse=True)
            finished.extend(live[64:])
            live = live[:64]
        active = live
    return finished + active


def _points(path):
    points = []
    for i, (x, y, left, right) in enumerate(path):
        if i and y - path[i - 1][1] > 13:
            points.append(None)
        if right - left > 9:
            # A steep stroke can traverse most of a panel in just one row.
            before = path[i - 1][0] if i else x
            after = path[i + 1][0] if i + 1 < len(path) else x
            ends = [left + 1, right - 1]
            if before > after:
                ends.reverse()
            points.extend([[end, y] for end in ends])
        else:
            points.append([round(x, 2), y])
    return points


def decode(rgb, prob=None):
    """Trace a uint8 RGB window with optional H x W float probabilities."""
    if not rgb.size:
        return []
    if prob is None:
        prob = _visual(rgb)
    tracks = _link(_runs(rgb, prob))
    height = len(rgb)
    good = [t for t in tracks if t.peak >= .60 and t.clean >= min(32, .2 * height)
            and len(t.path) >= .25 * height]
    good.sort(key=lambda t: t.clean, reverse=True)
    curves = [_points(t.path) for t in good[:300]]
    return [curve for curve in curves if len(curve) > 1]
