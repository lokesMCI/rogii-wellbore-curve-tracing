"""edge-windows variant: production rule (exists*quality >= 0.4) with min_length 50 (the metric's own MIN_LEN)
and a fallback that always keeps the top-scoring candidate of a window when the rule keeps nothing.
Nothing is fitted: 0.4 is the production threshold, 50 is the metric constant, so the score is out-of-fold trivially."""
import kit

THRESHOLD, MIN_LENGTH = .4, 50


def select(key, checkpoint="a60"):
    out = []
    for y, cands in kit.candidates(key, checkpoint):
        valid = [(e * q, c) for e, q, c in cands if c is not None and any(p is not None for p in c)]
        kept = [c for s, c in valid if s >= THRESHOLD and kit.length(c) >= MIN_LENGTH]
        if not kept and valid:
            kept = [max(valid, key=lambda t: t[0])[1]]
        out.append((y, kept))
    return out


if __name__ == "__main__":
    for key in kit.WELLS:
        kit.write("pred_edge", key, select(key))
    new = kit.score("pred_edge")
    try:
        base = kit.score("pred_baseline")
    except FileNotFoundError:
        for key in kit.WELLS:
            kit.write("pred_baseline", key, kit.baseline(key))
        base = kit.score("pred_baseline")
    kit.paired(new, base)
