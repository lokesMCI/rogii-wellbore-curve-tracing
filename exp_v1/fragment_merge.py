"""Fragment-merge: join complementary fragments of a window into one curve (parts separated by null)."""
import kit

def _ends(c):
    pts = [p for p in c if p is not None]
    top = min(pts, key=lambda p: p[1]); bot = max(pts, key=lambda p: p[1])
    return top, bot

def merge_window(cands, s_min=.15, rule="max", gap=100, d0=25, k=1.0, max_overlap=.10, span_max=.9,
                 threshold=.4, min_length=60):
    items = []
    for e, q, c in cands:
        if c is None or e * q < s_min or not any(p is not None for p in c):
            continue
        top, bot = _ends(c)
        items.append(dict(s=e * q, c=c, top=top, bot=bot, L=kit.length(c)))
    pairs = []
    for i, a in enumerate(items):          # a = upper fragment
        sa = a["bot"][1] - a["top"][1]
        if sa >= span_max * kit.WINDOW:
            continue
        for j, b in enumerate(items):      # b = lower fragment
            if i == j:
                continue
            sb = b["bot"][1] - b["top"][1]
            if sb >= span_max * kit.WINDOW or b["top"][1] <= a["top"][1] or b["bot"][1] <= a["bot"][1]:
                continue
            g = b["top"][1] - a["bot"][1]
            if g > gap or -g > max_overlap * max(1., min(sa, sb)):
                continue
            dx = abs(b["top"][0] - a["bot"][0])
            if dx > d0 + k * abs(g):
                continue
            pairs.append((dx + .5 * abs(g), i, j))
    nxt, prv = {}, {}
    for _, i, j in sorted(pairs):
        if i in nxt or j in prv:
            continue
        nxt[i] = j; prv[j] = i
    out = []
    for i in range(len(items)):
        if i in prv:
            continue
        chain = [i]
        while chain[-1] in nxt:
            chain.append(nxt[chain[-1]])
        its = [items[t] for t in chain]
        if rule == "max":
            s = max(t["s"] for t in its)
        else:
            s = sum(t["s"] * t["L"] for t in its) / max(1e-9, sum(t["L"] for t in its))
        curve = []
        for t in its:
            if curve:
                curve.append(None)
            curve.extend(t["c"])
        if s >= threshold and sum(t["L"] for t in its) >= min_length:
            out.append(curve)
    return out

def select_cfg(key, cfg, cands=None):
    return [(y, merge_window(c, **cfg)) for y, c in (cands or kit.candidates(key))]


# Spec'd variant (pool >= .15, merged score = max, gap <= 100 rows, |dx| <= 25 + 1.0*|gap|). Nothing fitted.
# MEASURED: no gain (0.83497 vs baseline 0.83500); kit.baseline remains the best selector.
CFG = dict(s_min=.15, rule="max", gap=100, d0=25, k=1.0)

def select(key):
    return select_cfg(key, CFG)

if __name__ == "__main__":
    for key in kit.WELLS:
        kit.write("pred_baseline", key, kit.baseline(key)); kit.write("pred_fm", key, select(key))
    kit.paired(kit.score("pred_fm"), kit.score("pred_baseline"))
