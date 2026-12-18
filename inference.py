"""Inference at half resolution, with vertical context across scoring boundaries."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
import torch

from network import CurveNet

Image.MAX_IMAGE_PIXELS = None
cv2.setNumThreads(1)
WINDOW = 1600
HALO = 64


def load_model(path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = CurveNet(state["head.weight"].shape[1])
    model.load_state_dict(state)
    model.eval().to(device, memory_format=torch.channels_last)
    if device.type == "cuda":
        model.half()
    return model


def windows(path, limit=None):
    with Image.open(path) as image:
        width, height = image.size
        starts = list(range(0, height, WINDOW))
        if limit and limit < len(starts):
            indices = np.linspace(.1, .85, limit) * len(starts)
            starts = [starts[int(i)] for i in indices]
        for start in starts:
            top, bottom = max(start - HALO, 0), min(start + WINDOW + HALO, height)
            region = np.asarray(image.crop((0, top, width, bottom)).convert("RGB"))
            pad_top = HALO - start + top
            pad_bottom = WINDOW + 2 * HALO - len(region) - pad_top
            padded = cv2.copyMakeBorder(region, pad_top, pad_bottom, 0, -width % 32, cv2.BORDER_REPLICATE)
            half = cv2.resize(padded, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
            yield start, min(WINDOW, height - start), width, half


@torch.inference_mode()
def predict(model, batch):
    weight = next(model.parameters())
    data = torch.from_numpy(np.stack(batch)).to(weight.device, dtype=weight.dtype)
    logits = model(1 - data.permute(0, 3, 1, 2) / 255)
    out = logits[:, :, HALO // 2: -HALO // 2].sigmoid()
    return (out * 255).round().byte().contiguous().cpu().numpy()


def cache_validation(weights, folder, limit, count):
    folder = Path(folder)
    folder.mkdir(exist_ok=True)
    model = load_model(weights)
    for path in sorted(Path("data/train_images_b12").glob("*.tif"))[:count]:
        for y, h, w, half in windows(path, limit):
            name = folder / f"{path.stem}_{y}.npz"
            probs = predict(model, [half])[0, :, :(h + 1)//2, :(w + 1)//2]
            np.savez_compressed(name, probs=probs, h=h, w=w)
        print(path.stem, flush=True)


if __name__ == "__main__":
    import argparse
    args = argparse.ArgumentParser(description="Cache validation predictions for decoder experiments")
    args.add_argument("weights")
    args.add_argument("folder")
    args.add_argument("--windows", dest="limit", type=int, default=4)
    args.add_argument("--count", type=int, default=16)
    cache_validation(**vars(args.parse_args()))
