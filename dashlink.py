"""Dash/dot-aware linking for ROGII curve tracing. Drop-in replacement for trace.decode.

    from dashlink import decode          # same signature and output as trace.decode

Differences from trace.py:
  * components too small to be a stroke (single dashes, dots) are kept as fragments
    instead of being discarded;
  * linking is a global, cost-ordered end-to-end matching (every fragment has two ends, each
    end is used at most once) with direction terms, instead of a greedy top-down scan;
  * a link is bridged with a straight segment when it is short or matches the dash rhythm of
    its chain, otherwise a null (pen lift) is emitted.
"""
from dataclasses import dataclass

import cv2
import numpy as np

cv2.setNumThreads(1)


@dataclass
class Stroke:
    points: np.ndarray      # float32 [n, 2] (x, y), half-resolution, ordered along the curve
    strength: float
    small: bool = False     # single dash/dot that trace.py would have discarded
    mass: float = 0.0


def centerline(ys, xs, values):
    # unchanged from trace.py
    y, first = np.unique(ys, return_index=True)
    weight = np.add.reduceat(values.astype(float), first)
    x = np.add.reduceat(xs * values.astype(float), first) / weight
    left = np.minimum.reduceat(xs, first)
    right = np.maximum.reduceat(xs, first)
    wide = (right - left) > 5
    increasing = np.gradient(x) >= 0 if len(x) > 1 else np.ones(1, bool)
    start = np.where(increasing, left + 1, right - 1)
    end = np.where(increasing, right - 1, left + 1)
    positions = np.cumsum(wide) + np.arange(len(y))
    points = np.empty((len(y) + wide.sum(), 2), np.float32)
    points[positions, 0] = np.where(wide, end, x)
    points[positions, 1] = y
    points[positions[wide] - 1, 0] = start[wide]
    points[positions[wide] - 1, 1] = y[wide]
    return points


def fragment(ys, xs, values):
    """Centerline of a small blob (dash or dot): its principal axis, so flat dashes keep both ends."""
    w = values.astype(np.float64)
    cx, cy = np.average(xs, weights=w), np.average(ys, weights=w)
    if len(xs) < 3:
        return np.array([[cx, cy]], np.float32)
    d = np.stack([xs - cx, ys - cy], 1)
    cov = (d * w[:, None]).T @ d / w.sum()
    val, vec = np.linalg.eigh(cov)
    axis = vec[:, 1]
    if axis[1] < 0 or (axis[1] == 0 and axis[0] < 0):
        axis = -axis
    t = d @ axis
    lo, hi = t.min(), t.max()
    if hi - lo < 1.5:
        return np.array([[cx, cy]], np.float32)
    n = max(2, int((hi - lo) // 3) + 1)
    # piecewise mean along the axis keeps a slightly bent dash on its ink
    bins = np.minimum(((t - lo) / (hi - lo) * n).astype(int), n - 1)
    pts = [[np.average(xs[bins == b], weights=w[bins == b]), np.average(ys[bins == b], weights=w[bins == b])]
           for b in range(n) if (bins == b).any()]
    pts[0] = [cx + axis[0] * lo, cy + axis[1] * lo]
    pts[-1] = [cx + axis[0] * hi, cy + axis[1] * hi]
    return np.array(pts, np.float32)


def strokes(plane, threshold, min_area=3):
    support = cv2.compare(plane, threshold, cv2.CMP_GE)
    linked = cv2.morphologyEx(support, cv2.MORPH_CLOSE, np.ones((7, 3), np.uint8))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(linked)
    out = []
    for label in range(1, len(stats)):
        x, y, w, h, area = stats[label]
        if area < min_area:
            continue
        region = np.s_[y:y+h, x:x+w]
        yy, xx = np.nonzero((labels[region] == label) & (support[region] != 0))
        if len(yy) < min_area:
            continue
        values = plane[region][yy, xx]
        big = h >= 12 and yy[-1] - yy[0] >= 8
        points = centerline(yy + y, xx + x, values) if big else fragment(yy + y, xx + x, values)
        out.append(Stroke(points, float(values.mean()), not big, float(len(points) * values.mean()) if big
                          else float(max(h, w) * values.mean())))
    return out


def _end(points, tail):
    """(position, outward unit direction or None) of one end of a stroke."""
    p = points[::-1] if tail else points
    a = p[0]
    if len(p) < 2:
        return a, None
    k = 1
    while k < len(p) - 1 and np.hypot(*(p[k] - a)) < 5:
        k += 1
    d = a - p[k]
    n = np.hypot(*d)
    return a, (d / n if n > 0 else None)


def link(parts, max_gap, short=16.0, turn=1.5):
    OFFSET = short * (1.0 + turn)     # a long hop competes with short hops that turn
    """Cost-ordered end-to-end matching. Returns chains: lists of (stroke, reversed)."""
    n = len(parts)
    if n == 0:
        return []
    ends = [_end(p.points, t) for p in parts for t in (False, True)]     # node 2i = head, 2i+1 = tail
    pos = np.array([e[0] for e in ends], np.float32)
    cand, far = [], []
    order = np.argsort(pos[:, 1], kind='stable')
    ysorted = pos[order, 1]
    for a in range(2 * n):
        pa, da = ends[a]
        lo = np.searchsorted(ysorted, pa[1] - short)
        hi = np.searchsorted(ysorted, pa[1] + max_gap, 'right')
        for b in order[lo:hi]:
            if b // 2 == a // 2 or (b < a and abs(pos[b, 1] - pa[1]) <= short):
                continue
            pb, db = ends[b]
            v = pb - pa
            d = float(np.hypot(*v))
            if d > max_gap:
                continue
            sa, sb = parts[a // 2], parts[b // 2]
            if d <= short:
                # short hop (dash gap): any direction, but penalise turning away from the stroke direction
                u = v / d if d > 0 else None
                pen = 0.0
                for dirn, sign in ((da, 1.0), (db, -1.0)):
                    if dirn is not None and u is not None:
                        pen += 1.0 - float(dirn @ u) * sign
                    else:
                        pen += 0.35
                if pen > 2.6:
                    continue
                cost = d * (1.0 + turn * pen)
            else:
                # long hop (occlusion / missing ink): trace.py rule, only downward from a tail to a head
                if (a % 2 == 0 and not sa.small) or (b % 2 == 1 and not sb.small):
                    continue        # a dash has no intrinsic head or tail
                gap = float(v[1]); dist = abs(float(v[0]))
                if not (0 < gap and dist < 16 + .9 * gap):
                    continue
                if (sa.small or sb.small) and not (d <= 2.5 * short and dist < 6 + .35 * gap):
                    continue        # a dash may only make a modest, near-vertical long hop
                cost = OFFSET + dist + .4 * gap
                far.append((cost, a, b, d))
                continue
            cand.append((cost, a, b, d))
    cand = sorted(cand)
    mate = [-1] * (2 * n)
    root = list(range(n))

    def find(i):
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    solid = [not p.small for p in parts]     # per chain: holds a real stroke or at least three dashes
    count = [1] * n
    for phase in (sorted([c + (False,) for c in cand] + [c + (True,) for c in far]),):
        for cost, a, b, d, is_far in phase:
            if mate[a] >= 0 or mate[b] >= 0:
                continue
            ra, rb = find(a // 2), find(b // 2)
            if ra == rb:
                continue
            if is_far and not ((solid[ra] or count[ra] >= 3) and (solid[rb] or count[rb] >= 3)):
                continue
            root[ra] = rb
            solid[rb] = solid[rb] or solid[ra]
            count[rb] += count[ra]
            mate[a], mate[b] = b, a
    chains = []
    seen = [False] * n
    for i in range(n):
        if seen[i]:
            continue
        for start in (2 * i, 2 * i + 1):          # chain starts at an unmatched end
            if mate[start] < 0:
                break
        else:
            continue
        # only start from the chain's first free end once
        node, chain = start, []
        while True:
            s = node // 2
            seen[s] = True
            chain.append((parts[s], node % 2 == 1))
            other = node ^ 1
            if mate[other] < 0:
                break
            node = mate[other]
        first = chain[0][0].points[-1 if chain[0][1] else 0]
        last = chain[-1][0].points[0 if chain[-1][1] else -1]
        if last[1] < first[1]:
            chain = [(s, not r) for s, r in reversed(chain)]
        chains.append(chain)
    return chains


def decode(probs, height, width, threshold=85, min_fraction=.23, max_gap=105, mono=False,
           bridge=18.0, rhythm=2.5):
    """Same contract as trace.decode. `bridge` (half-res px): links up to this length are drawn; longer links
    are drawn only if they are within `rhythm` x the median gap of a dashed chain, otherwise a null is emitted."""
    curves = []
    planes = probs[:1] if mono else probs[1:]
    need = min_fraction * min(800, height / 2) * 190
    for plane in planes:
        for chain in link(strokes(plane, threshold), max_gap):
            pieces = [s.points[::-1] if r else s.points for s, r in chain]
            gaps = [float(np.hypot(*(b[0] - a[-1]))) for a, b in zip(pieces[:-1], pieces[1:])]
            drops = [abs(float(b[0, 1] - a[-1, 1])) for a, b in zip(pieces[:-1], pieces[1:])]
            # bridged gaps are part of the curve, so they count towards its mass
            mass = sum(s.mass for s, _ in chain) + sum(g for g in gaps if g <= bridge) * np.mean([s.strength for s, _ in chain])
            if mass < need:
                continue
            small = sum(s.small for s, _ in chain)
            dashed = len(gaps) >= 4 and small >= 0.5 * len(chain)
            limit = max(bridge, rhythm * float(np.median(gaps))) if dashed else bridge
            curve = []
            for k, pts in enumerate(pieces):
                if len(pts) > 2:
                    pts = cv2.approxPolyDP(np.ascontiguousarray(pts), .65, False).reshape(-1, 2)
                pts = np.minimum(np.rint(pts * 2 + .5).astype(int), [width - 1, height - 1])
                if k and gaps[k - 1] > limit and not (drops[k - 1] <= bridge and gaps[k - 1] <= 40):
                    curve.append(None)
                curve.extend(pts.tolist())
            if sum(p is not None for p in curve) >= 2:
                curves.append(curve)
    return curves
