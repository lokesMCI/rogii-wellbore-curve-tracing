"""bridge-extend: UNMEASURED (the sweep did not finish inside the time budget). Fixed constants, nothing fitted.
select(key) keeps kit.baseline's candidates and, inside each one, joins parts whose ends are within a few rows
of each other, optionally drops short parts and extends ends near the window border."""
import numpy as np
import kit

PARAMS = dict(neg=8, bridge=8, bridge_dx=1e9, minpart=0, ext=0, slope=False)   # not tuned, not scored


def split(curve):
    parts, part = [], []
    for p in list(curve) + [None]:
        if p is None:
            if part:
                parts.append(np.array(part, float))
            part = []
        else:
            part.append(p)
    return parts


def transform(parts, neg=0, bridge=0, bridge_dx=1e9, minpart=0, ext=0, slope=True, K=8, H=1599.):
    if not parts:
        return parts
    parts = sorted(parts, key=lambda a: a[0, 1])
    if bridge > 0:
        out = [parts[0]]
        for a in parts[1:]:
            b = out[-1]
            dy = a[0, 1] - b[-1, 1]
            if -neg <= dy <= bridge and (dy > 0 or neg > 0) and abs(a[0, 0] - b[-1, 0]) <= bridge_dx:
                out[-1] = np.concatenate([b, a])
            else:
                out.append(a)
        parts = out
    if minpart > 0:
        parts = [a for a in parts if np.hypot(*np.diff(a, axis=0).T).sum() >= minpart]
        if not parts:
            return parts
    if ext > 0:
        i = int(np.argmin([a[0, 1] for a in parts])); a = parts[i]; y0 = a[0, 1]
        if 0 < y0 <= ext and len(a) >= 2:
            k = min(K, len(a) - 1)
            s = (a[k, 0] - a[0, 0]) / max(a[k, 1] - y0, 1e-6) if slope else 0.
            parts[i] = np.concatenate([[[a[0, 0] - s * y0, 0.]], a])
        i = int(np.argmax([a[-1, 1] for a in parts])); a = parts[i]; y1 = a[-1, 1]
        if 0 < H - y1 <= ext and len(a) >= 2:
            k = min(K, len(a) - 1)
            s = (a[-1, 0] - a[-1 - k, 0]) / max(y1 - a[-1 - k, 1], 1e-6) if slope else 0.
            parts[i] = np.concatenate([a, [[a[-1, 0] + s * (H - y1), H]]])
    return parts


def join(parts):
    out = []
    for a in parts:
        if out:
            out.append(None)
        out.extend([float(x), float(y)] for x, y in a)
    return out


def select(key):
    result = []
    for y, curves in kit.baseline(key):
        kept = []
        for c in curves:
            parts = [a for a in transform(split(c), **PARAMS) if len(a) >= 2]
            if parts:
                kept.append(join(parts))
        result.append((y, kept))
    return result


if __name__ == "__main__":
    for key in kit.WELLS:
        kit.write("pred_bridge_extend", key, select(key))
    new = kit.score("pred_bridge_extend")
    for key in kit.WELLS:
        kit.write("pred_baseline", key, kit.baseline(key))
    kit.paired(new, kit.score("pred_baseline"))
