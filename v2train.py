"""Train the v2 curve model on cached half-resolution windows (run directory holds config, well list, checkpoints)."""
import argparse
import copy
import csv
import hashlib
import json
import math
import random
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import wells
from prepare import labels, segments
from v2net import CurveFormer, objective

cv2.setNumThreads(1)
ROWS = 1728
MAX_WIDTH = 2560
MIX = {"rgb": .62, "bilevel": .19, "palette": .19}


def is_cal(key):
    """Three fifths of b11 are held out for calibration and never trained on."""
    return int(hashlib.md5(key.encode()).hexdigest(), 16) % 5 < 3


def train_wells():
    with open("data/train_manifest.csv") as file:
        part = {r["id"]: r["part"] for r in csv.DictReader(file)}
    out = []
    for meta in Path("cache").glob("*/meta.json"):
        name = meta.parent.name
        source = name.split("~")[0]
        if name.endswith(".tmp") or part.get(source) in (None, "b12") or (part[source] == "b11" and is_cal(source)):
            continue
        out.append(name)
    return sorted(out)


def truth(source):
    """Curves (list of lists of N,2 arrays) and zones (Z,4) of a well, from a compact per-well file."""
    path = Path("cache") / source / "labels.npz"
    if not path.exists():
        row = labels(source)
        parts = [list(segments(c)) for c in json.loads(row["curves"])]
        flat = [s for c in parts for s in c]
        temp = path.with_name(f"labels{random.getrandbits(40)}.tmp.npz")
        np.savez(temp, points=np.concatenate(flat) if flat else np.zeros((0, 2), np.float32),
                 sizes=np.array([len(s) for s in flat], np.int64), counts=np.array([len(c) for c in parts], np.int64),
                 zone=np.asarray(json.loads(row["zone"]), dtype=np.float32).reshape(-1, 4))
        temp.replace(path)
    with np.load(path) as file:
        pieces = np.split(file["points"], np.cumsum(file["sizes"])[:-1]) if len(file["sizes"]) else []
        curves, start = [], 0
        for n in file["counts"]:
            curves.append(pieces[start:start + n])
            start += n
        return curves, file["zone"]


def draw(well, top, left, width, scale=1.):
    """Window image with per-curve masks at network resolution (half native times scale)."""
    curves, zones = truth(wells.meta(well)["source"])
    image, real = wells.get_window(well, top, left, width, ROWS)
    if scale != 1:
        size = (int(round(image.shape[1] * scale / 32)) * 32, int(round(image.shape[0] * scale)))
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        real = cv2.resize(real.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
    h, w = image.shape[:2]
    factor = np.array([w / width, h / ROWS], np.float32)
    origin = np.array([left, top], np.float32)
    zone = np.zeros((h, w), np.uint8)
    for z in zones:
        a = np.floor((z[:2] - origin) * factor).astype(int)
        b = np.ceil((z[2:] - origin) * factor).astype(int)
        cv2.rectangle(zone, tuple(a.tolist()), tuple(b.tolist()), 1, -1)
    zone &= real
    masks = []
    for curve in curves:
        mask = np.zeros((h, w), np.uint8)
        for s in curve:
            if s[:, 1].max() < top - 8 or s[:, 1].min() > top + ROWS + 8:
                continue
            cv2.polylines(mask, [np.rint((s - origin) * factor).astype(np.int32)], False, 1, 2)
        mask &= zone
        if mask.sum() >= 24:
            masks.append(mask)
    masks = np.stack(masks) if masks else np.zeros((0, h, w), np.uint8)
    return image, masks, zone, real


def augment(image, rng):
    image = image.astype(np.float32) / 255
    colour = (np.ptp(image[::4, ::4], 2) > .05).any()
    if colour and rng.random() < .5:
        image = image[:, :, rng.sample(range(3), 3)]
    if rng.random() < .3:
        image = image ** rng.uniform(.6, 1.6)
    if rng.random() < .2:  # faint ink
        image = 1 - (1 - image) * rng.uniform(.35, .9)
    if rng.random() < .15:
        image = cv2.GaussianBlur(image, (0, 0), rng.uniform(.4, 1.))
    if rng.random() < .15:
        image = image + np.random.normal(0, rng.uniform(.01, .04), image.shape).astype(np.float32)
    return np.clip(image, 0, 1)


class Windows(Dataset):
    def __init__(self, length, fixed=None, seed=0):
        self.length, self.fixed, self.seed, self.seen, self.depth = length, fixed, seed, 0, {}
        self.refresh()

    def refresh(self):
        self.groups = {}
        for name in train_wells():
            self.groups.setdefault(wells.meta(name)["mode"], []).append(name)

    def __len__(self):
        return self.length

    def ys(self, well):
        source = wells.meta(well)["source"]
        if source not in self.depth:
            pts = [s[::16, 1] for c in truth(source)[0] for s in c]
            self.depth[source] = np.concatenate(pts) if pts else np.zeros(1, np.float32)
        return self.depth[source]

    def __getitem__(self, index):
        if self.fixed:
            well, top, left, width = self.fixed[index % len(self.fixed)]
            image, masks, zone, real = draw(well, top, left, width)
            image = image.astype(np.float32) / 255
        else:
            rng = random.Random(self.seed * 1_000_003 + index)
            self.seen += 1
            if self.seen % 3000 == 0:  # the cache may still be growing
                self.refresh()
            modes = [m for m in MIX if self.groups.get(m)]
            well = rng.choice(self.groups[rng.choices(modes, [MIX[m] for m in modes])[0]])
            m, ys = wells.meta(well), self.ys(well)
            top = int(ys[rng.randrange(len(ys))] - rng.uniform(0, ROWS)) // 2 * 2
            width = min(MAX_WIDTH, -(-m["width"] // 64) * 64)
            left = rng.randrange(0, m["width"] - width + 64, 64) if m["width"] > width else 0
            scale = rng.choice([1, 1, 1, rng.uniform(.75, 1.)]) if width > 1024 else rng.choice([1, 1, rng.uniform(.75, 1.3)])
            image, masks, zone, real = draw(well, top, left, width, scale)
            image = augment(image, rng)
            if rng.random() < .5:
                image, masks, zone, real = image[:, ::-1], masks[:, :, ::-1], zone[:, ::-1], real[:, ::-1]
            if rng.random() < .5:
                image, masks, zone, real = image[::-1], masks[:, ::-1], zone[::-1], real[::-1]
            h = image.shape[0]
            if h > 864:  # keep memory bounded when zoomed in
                a = rng.randrange(0, h - 864 + 1)
                image, masks, zone, real = image[a:a + 864], masks[:, a:a + 864], zone[a:a + 864], real[a:a + 864]
                masks = masks[masks.reshape(len(masks), -1).sum(1) >= 24]
            if image.shape[1] > 1280:
                a = rng.randrange(0, image.shape[1] - 1280 + 1)
                image, masks, zone, real = image[:, a:a + 1280], masks[:, :, a:a + 1280], zone[:, a:a + 1280], real[:, a:a + 1280]
                masks = masks[masks.reshape(len(masks), -1).sum(1) >= 24]
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a))
        return t(image), t(masks).bool(), t(zone).bool(), t(real).bool()


def collate(items):
    h = -(-max(i[0].shape[0] for i in items) // 32) * 32
    w = -(-max(i[0].shape[1] for i in items) // 32) * 32
    batch = torch.ones((len(items), h, w, 3))
    real = torch.zeros((len(items), h, w), dtype=torch.bool)
    for k, item in enumerate(items):
        batch[k, :item[0].shape[0], :item[0].shape[1]] = item[0]
        real[k, :item[3].shape[0], :item[3].shape[1]] = item[3]
    return batch, [i[1] for i in items], [i[2] for i in items], real


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True)
    parser.add_argument("--steps", type=int, default=60000)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--encoder", default="convnext_tiny.in12k_ft_in1k")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--encoder-lr", type=float, default=6e-5)
    parser.add_argument("--warmup", type=int, default=1000)
    parser.add_argument("--save", type=int, default=1000)
    parser.add_argument("--overfit", type=int, default=0, help="train on this many fixed windows without augmentation")
    parser.add_argument("--seed", type=int, default=717)
    args = parser.parse_args()
    run = Path("runs") / args.run
    run.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    fixed = None
    if args.overfit:
        names = train_wells()
        fixed = []
        rng = random.Random(1)
        while len(fixed) < args.overfit:
            well = rng.choice(names)
            m = wells.meta(well)
            pts = np.concatenate([s[:, 1] for c in truth(m["source"])[0] for s in c])
            top = int(rng.choice(pts.tolist())) // 1600 * 1600 - 64
            fixed.append((well, top, 0, min(MAX_WIDTH, -(-m["width"] // 64) * 64)))
        (run / "fixed.json").write_text(json.dumps(fixed))
    data = Windows(args.steps * args.batch, fixed, args.seed)
    model = CurveFormer(args.encoder).cuda()
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    inside = [p for n, p in model.named_parameters() if n.startswith("encoder.")]
    outside = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    optim = torch.optim.AdamW([{"params": inside, "lr": args.encoder_lr}, {"params": outside, "lr": args.lr}], weight_decay=.05)
    curve = lambda s: min(1, (s + 1) / args.warmup) * (.02 + .98 * .5 * (1 + math.cos(math.pi * min(1, s / args.steps))))
    schedule = torch.optim.lr_scheduler.LambdaLR(optim, curve)
    scaler = torch.amp.GradScaler("cuda")
    first = 0
    state = run / "state.pt"
    if state.exists():
        saved = torch.load(state, weights_only=False)
        model.load_state_dict(saved["model"])
        ema.load_state_dict(saved["ema"])
        optim.load_state_dict(saved["optim"])
        schedule.load_state_dict(saved["schedule"])
        scaler.load_state_dict(saved["scaler"])
        first = saved["step"]
    names = train_wells()
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    (run / "config.json").write_text(json.dumps({**vars(args), "git": commit, "model": model.config, "wells_at_start": len(names)}, indent=1))
    (run / "wells.txt").write_text("\n".join(names) + "\n")
    data.seed = args.seed + first
    loader = DataLoader(data, batch_size=args.batch, num_workers=6, collate_fn=collate, pin_memory=True,
                        persistent_workers=True, prefetch_factor=4)
    print(len(names), "wells", {k: len(v) for k, v in data.groups.items()}, "start", first, flush=True)
    start, running = time.monotonic(), 0.
    step = first
    for batch, targets, zones, real in loader:
        if step >= args.steps:
            break
        step += 1
        x = batch.cuda(non_blocking=True).permute(0, 3, 1, 2).contiguous()
        targets = [t.cuda(non_blocking=True) for t in targets]
        zones = [z.cuda(non_blocking=True) for z in zones]
        negative = .1 + .4 * min(1, step / (.3 * args.steps))
        optim.zero_grad(set_to_none=True)
        try:
            with torch.autocast("cuda"):
                outputs, pixels, ink = model(x, real.cuda(non_blocking=True))
            loss = objective(outputs, pixels, ink, targets, zones, negative)
            if not torch.isfinite(loss):
                print("non-finite loss, batch skipped", flush=True)
                continue
            scaler.scale(loss).backward()
        except torch.OutOfMemoryError:
            del x, targets, zones
            outputs = pixels = ink = loss = None
            optim.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            print("out of memory, batch skipped", flush=True)
            continue
        scaler.unscale_(optim)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optim)
        scaler.update()
        schedule.step()
        decay = min(.9995, (1 + step) / (10 + step))
        with torch.no_grad():
            for a, b in zip(ema.parameters(), model.parameters()):
                a.lerp_(b, 1 - decay)
        running += loss.item()
        if step % 50 == 0:
            rate = (step - first) * args.batch / (time.monotonic() - start)
            print(f"step {step}/{args.steps} loss {running/50:.4f} {rate:.2f} windows/s", flush=True)
            running = 0.
        if step % args.save == 0 or step == args.steps:
            temp = run / "state.tmp"
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "optim": optim.state_dict(),
                        "schedule": schedule.state_dict(), "scaler": scaler.state_dict(), "step": step,
                        "windows": step * args.batch, "config": model.config}, temp)
            temp.replace(state)
            if step % 5000 == 0:
                torch.save({"ema": ema.state_dict(), "config": model.config, "step": step}, run / f"ema{step}.pt")


if __name__ == "__main__":
    main()
