"""Train the instance model on whole scoring windows read straight from the scans."""
import argparse
import json
import random
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from instnet import InstNet, objective
from prepare import labels, segments

Image.MAX_IMAGE_PIXELS = None
cv2.setNumThreads(1)
ROWS = 1728  # one 1600-row window with a 64-row halo on both sides
MAX_WIDTH = 2560


class Windows(Dataset):
    def __init__(self, paths, length):
        self.length, self.cache = length, {}
        self.groups = {}
        for path in paths:
            with Image.open(path) as image:
                self.groups.setdefault({"1": "bilevel", "P": "palette"}.get(image.mode, "rgb"), []).append(path)
        print({k: len(v) for k, v in self.groups.items()}, flush=True)

    def __len__(self):
        return self.length

    def well(self, path):
        if path not in self.cache:
            row = labels(path.stem)
            curves = [list(segments(c)) for c in json.loads(row["curves"])]
            curves = [c for c in curves if c]
            ys = np.concatenate([s[:, 1] for c in curves for s in c]) if curves else np.zeros(1)
            self.cache[path] = curves, np.asarray(json.loads(row["zone"]), dtype=np.float32).reshape(-1, 4), ys
        return self.cache[path]

    def __getitem__(self, index):
        # match the colour-mode mix of the test set, where bilevel and palette scans are far more common
        path = random.choice(self.groups[random.choices(["rgb", "bilevel", "palette"], [.62, .19, .19])[0]])
        curves, zones, ys = self.well(path)
        with Image.open(path) as image:
            width, height = image.size
            anchor = float(ys[random.randrange(len(ys))])
            top = int(np.clip(anchor - random.uniform(0, ROWS), 0, max(0, height - ROWS)))
            left = random.randrange(0, width - MAX_WIDTH + 1, 32) if width > MAX_WIDTH else 0
            right = min(width, left + MAX_WIDTH)
            crop = image.crop((left, top, right, min(height, top + ROWS)))
            if crop.mode not in ("1", "P") and random.random() < .25:
                # imitate the bilevel and palette scans that dominate the non-colour part of the test set
                kind = random.random()
                if kind < .4:
                    grey = np.asarray(crop.convert("L"))
                    level = cv2.threshold(grey, 0, 255, cv2.THRESH_OTSU)[0] + random.uniform(-30, 30)
                    crop = Image.fromarray(((grey > level) * 255).astype(np.uint8))
                elif kind < .55:
                    crop = crop.convert("1")
                else:
                    crop = crop.convert("RGB").quantize(random.randint(2, 16), dither=random.choice([Image.Dither.NONE, Image.Dither.FLOYDSTEINBERG]))
            rgb = np.asarray(crop.convert("RGB"))
        h, w = (rgb.shape[0] + 1) // 2, (rgb.shape[1] + 1) // 2
        rgb = cv2.copyMakeBorder(rgb, 0, rgb.shape[0] % 2, 0, rgb.shape[1] % 2, cv2.BORDER_REPLICATE)
        half = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA)
        valid = np.zeros((h, w), np.uint8)
        origin = np.array([left, top], np.float32)
        for z in zones:
            a = np.floor((z[:2] - origin) / 2).astype(int)
            b = np.ceil((z[2:] - origin) / 2).astype(int)
            cv2.rectangle(valid, tuple(a.tolist()), tuple(b.tolist()), 1, -1)
        masks = []
        for curve in curves:
            mask = np.zeros((h, w), np.uint8)
            for s in curve:
                if s[-1, 1] < s[0, 1]:
                    lo, hi = s[:, 1].min(), s[:, 1].max()
                else:
                    lo, hi = s[0, 1], s[-1, 1]
                if hi < top - 8 or lo > top + ROWS + 8:
                    lo, hi = s[:, 1].min(), s[:, 1].max()
                    if hi < top - 8 or lo > top + ROWS + 8:
                        continue
                cv2.polylines(mask, [np.rint((s - origin) / 2).astype(np.int32)], False, 1, 2)
            mask &= valid
            if mask.sum() >= 24:
                masks.append(mask)
        masks = np.stack(masks) if masks else np.zeros((0, h, w), np.uint8)
        return torch.from_numpy(half), torch.from_numpy(masks).bool(), torch.from_numpy(valid).bool()


def collate(items):
    h = max(i[0].shape[0] for i in items)
    w = max(i[0].shape[1] for i in items)
    h, w = -(-h // 16) * 16, -(-w // 16) * 16
    batch = torch.full((len(items), h, w, 3), 255, dtype=torch.uint8)
    for k, (half, _, _) in enumerate(items):
        batch[k, :half.shape[0], :half.shape[1]] = half
    return batch, [i[1] for i in items], [i[2] for i in items]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--base", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--name", default="inst")
    parser.add_argument("--init")
    parser.add_argument("--seed", type=int, default=717)
    args = parser.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    paths = sorted(p for p in Path("data").glob("train_images_b*/*.tif") if p.parent.name != "train_images_b12")
    Path(args.name + ".txt").write_text("\n".join(p.stem for p in paths) + "\n")
    loader = DataLoader(Windows(paths, args.steps * args.batch), batch_size=args.batch, num_workers=6,
                        collate_fn=collate, pin_memory=True, worker_init_fn=lambda i: random.seed(args.seed + i))
    model = InstNet(args.base).cuda().to(memory_format=torch.channels_last)
    if args.init:
        model.load_state_dict(torch.load(args.init, weights_only=True))
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optim, args.lr, total_steps=args.steps, pct_start=.05)
    scaler = torch.amp.GradScaler("cuda")
    print(len(paths), "wells", sum(p.numel() for p in model.parameters()) / 1e6, "M parameters", flush=True)
    start, running = time.monotonic(), 0.
    for step, (batch, targets, valids) in enumerate(loader, 1):
        x = 1 - batch.cuda(non_blocking=True).permute(0, 3, 1, 2).float() / 255
        x = (x * (torch.rand((len(x), 1, 1, 1), device="cuda") * .4 + .8)).contiguous(memory_format=torch.channels_last)
        targets = [t.cuda(non_blocking=True) for t in targets]
        valids = [v.cuda(non_blocking=True) for v in valids]
        optim.zero_grad(set_to_none=True)
        with torch.autocast("cuda"):
            outputs, ink = model(x)
        loss = objective(outputs, ink, targets, valids)
        scaler.scale(loss).backward()
        scaler.unscale_(optim)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optim)
        scaler.update()
        schedule.step()
        running += loss.item()
        if step % 50 == 0:
            print(f"step {step}/{args.steps} loss {running/50:.4f} {time.monotonic()-start:.0f}s", flush=True)
            running = 0.
        if step % 1000 == 0 or step == args.steps:
            temp = Path(args.name + ".tmp")
            torch.save(model.state_dict(), temp)
            temp.replace(args.name + ".pt")


if __name__ == "__main__":
    main()
