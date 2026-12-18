"""Train from crops prepared with prepare.py."""
import argparse
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from network import CurveNet, objective


class Crops(Dataset):
    def __init__(self, paths):
        self.arrays = [np.load(path, mmap_mode="r") for path in paths]
        self.indices = [(i, j) for i, arr in enumerate(self.arrays) for j in range(len(arr))]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        i, j = self.indices[index]
        crop = self.arrays[i][j]
        if random.random() < .5:
            crop = crop[::-1]
        if random.random() < .5:
            crop = crop[:, ::-1]
        return torch.from_numpy(crop.copy())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--seed", type=int, default=717)
    parser.add_argument("--wells", type=int)
    parser.add_argument("--name", default="model")
    parser.add_argument("--init")
    parser.add_argument("--base", type=int, default=16)
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    paths = sorted(Path("crops").glob("????????.npy"))[:args.wells]
    Path(args.name + ".txt").write_text("\n".join(p.stem for p in paths) + "\n")
    dataset = Crops(paths)
    batches = DataLoader(dataset, batch_size=args.batch, shuffle=True, drop_last=True,
                         num_workers=2, pin_memory=device == "cuda", persistent_workers=True)
    model = CurveNet(args.base).to(device, memory_format=torch.channels_last)
    if args.init:
        model.load_state_dict(torch.load(args.init, weights_only=True, map_location=device))
    optim = torch.optim.AdamW(model.parameters(), weight_decay=.005)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optim, .002, epochs=args.epochs,
                                                  steps_per_epoch=len(batches), pct_start=.1)
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    print(device, len(paths), "wells", len(dataset), "crops", flush=True)
    for epoch in range(1, args.epochs + 1):
        start = time.monotonic()
        running = torch.zeros((), device=device)
        for i, batch in enumerate(batches, 1):
            batch = batch.to(device, non_blocking=True)
            rgb = batch[..., :3].permute(0, 3, 1, 2).float()
            gain = torch.rand((len(batch), 1, 1, 1), device=device) * .4 + .8
            x = (1 - rgb / 255) * gain
            optim.zero_grad(set_to_none=True)
            with torch.autocast(device, enabled=device == "cuda"):
                logits = model(x)
                loss = objective(logits, batch[..., 3])
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
            schedule.step()
            running += loss.detach()
            if i == 20 or i % 200 == 0 or i == len(batches):
                print(f"epoch {epoch} step {i}/{len(batches)} loss {running.item()/i:.5f} "
                      f"elapsed {time.monotonic()-start:.1f}s", flush=True)
        temp = Path(args.name + ".tmp")
        torch.save(model.state_dict(), temp)
        temp.replace(args.name + ".pt")


if __name__ == "__main__":
    main()
