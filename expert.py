"""Layout-specific row distributions for the dense central bundle."""
import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from bundles import roi, ROWS, COLS
from network import block


class BundleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = block(3, 16)
        self.down = nn.ModuleList([block(16, 32), block(32, 48), block(48, 64), block(64, 96)])
        self.up = nn.ModuleList([block(160, 64), block(112, 48), block(80, 32), block(48, 16)])
        self.logits = nn.Conv2d(16, 8, 1)
        self.count = nn.Linear(96, 3)

    def forward(self, x):
        skips = []
        x = self.stem(x)
        for layer in self.down:
            skips.append(x)
            x = layer(F.max_pool2d(x, 2))
        count = self.count(x.mean((2, 3)))
        for layer, skip in zip(self.up, reversed(skips)):
            x = layer(torch.cat((F.interpolate(x, scale_factor=2), skip), dim=1))
        return self.logits(x), count


def loss_fn(logits, count_logits, target, counts):
    valid = torch.arange(8, device=target.device)[None] < counts[:, None]
    classes = torch.clamp(counts - 6, min=0)
    logp = logits.float().log_softmax(dim=-1)
    # A soft target one pixel wide lets adjacent depths share gradients.
    x = torch.arange(COLS, device=target.device)
    soft = (-.5 * (x - target[..., None]).square()).softmax(dim=-1)
    nll = -(soft * logp).sum(-1).mean(-1)
    return (nll * valid).sum() / valid.sum().clamp_min(1) + F.cross_entropy(count_logits.float(), classes)


def train(epochs, batch):
    torch.manual_seed(124)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    paths = sorted(Path("bundles").glob("*.npz"))
    arrays = {key: [] for key in ("images", "targets", "counts")}
    for path in paths:
        with np.load(path) as data:
            for key in arrays:
                arrays[key].append(data[key])
    images, targets, counts = [torch.from_numpy(np.concatenate(values)).to(device) for values in arrays.values()]
    print("Wells", len(paths), "class counts", counts.bincount().tolist(), flush=True)
    model = BundleNet().to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), weight_decay=.005)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, .003, epochs=epochs,
                                                   steps_per_epoch=len(images)//batch, pct_start=.12)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    for epoch in range(epochs):
        total = torch.zeros((), device=device)
        for index in torch.randperm(len(images), device=device).split(batch):
            if len(index) < batch:
                break
            x = images[index].permute(0, 3, 1, 2).float()
            target = targets[index]
            if torch.rand(()).item() < .5:
                x = x.flip(2)
                target = target.flip(2)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logits, count_logits = model(1 - x / 255)
                loss = loss_fn(logits, count_logits, target, counts[index])
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total += loss.detach()
        print(epoch+1, "loss", total.item() / (len(images)//batch), flush=True)
        torch.save(model.state_dict(), "expert.tmp")
        Path("expert.tmp").replace("expert.pt")


def load_expert(weights, device):
    model = BundleNet()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.eval().to(device, memory_format=torch.channels_last)
    return model.half() if device.type == "cuda" else model


@torch.inference_mode()
def bundles(model, scan):
    from inference import HALO
    weight = next(model.parameters())
    width = scan[0][2]
    if not 1500 <= width <= 2600:
        return {}
    x0, x1 = roi(width)
    crops = [cv2.resize(img[HALO//2:HALO//2+800, x0//2:x1//2], (COLS, ROWS), interpolation=cv2.INTER_AREA)
             for _, _, _, img in scan]
    data = torch.from_numpy(np.stack(crops)).permute(0, 3, 1, 2).to(weight.device, dtype=weight.dtype)
    positions, confidence = [], []
    for chunk in data.split(32):
        maps, scores = model(1 - chunk / 255)
        probs = maps.float().softmax(-1)
        grid = torch.arange(COLS, device=weight.device)
        positions.append((probs @ grid.float()).cpu().numpy())
        confidence.append(scores.float().softmax(-1).cpu().numpy())
    scores = np.concatenate(confidence)
    mean = scores.mean(0)
    if mean[0] > .45:
        return {}
    count = int(mean[1:].argmax() + 7)
    result = {}
    for (y, h, _, _), lines, score in zip(scan, np.concatenate(positions), scores):
        if score[0] > .8 or h < 100:
            continue
        traces = []
        yy = np.arange(2, h, 4)
        for line in lines[:count]:
            xx = x0 + (line[:len(yy)] + .5) * (x1-x0) / COLS
            points = np.stack((xx, yy), axis=1).astype(np.float32)
            traces.append(cv2.approxPolyDP(points, .85, False).reshape(-1, 2).round().astype(int).tolist())
        result[y] = traces
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=24)
    train(**vars(parser.parse_args()))
