"""Set-aware rescoring head on the frozen v2 model.

One score per query, trained on ALL queries: target = metric-style F of the query's input-size mask against the
annotated curve it wins in a one-to-one match on F (0 for duplicates, fragments and background). The head sees the
query vector, exists/quality logits and mask evidence, and two self-attention layers over the window's queries.
"""
import argparse
import math
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader

from v2net import CurveFormer
from v2train import Windows, collate

EVIDENCE = 8


class Head(nn.Module):
    def __init__(self, dim=256, width=160):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(dim + EVIDENCE, width), nn.GELU(), nn.Linear(width, width))
        layer = nn.TransformerEncoderLayer(width, 4, 2 * width, dropout=.1, batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, 2)
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))

    def forward(self, q, evidence):
        return self.out(self.body(self.inp(torch.cat([q, evidence], -1)))).squeeze(-1)


def evidence(exists, quality, masks, ink):
    """exists, quality: Q logits. masks: Q,H,W probabilities. ink: H,W probabilities. -> Q,EVIDENCE."""
    hard = masks > .5
    area = hard.sum((1, 2)).clamp(min=1).float()
    p = exists.sigmoid() * quality.sigmoid()
    top = masks.argmax(0)
    order = torch.where(hard, p[:, None, None], p.new_zeros(())).max(0).values
    index = torch.arange(len(masks), device=masks.device)[:, None, None]
    return torch.stack([
        exists.clamp(-8, 8) / 4, quality.clamp(-8, 8) / 4,
        (masks * hard).sum((1, 2)) / area, area.log() / 10,
        (masks > .65).sum((1, 2)) / (masks > .35).sum((1, 2)).clamp(min=1),
        (hard & (top == index)).sum((1, 2)) / area,
        (hard & (order > p[:, None, None])).sum((1, 2)) / area,
        (ink[None] * hard).sum((1, 2)) / area], 1)


class Frozen:
    def __init__(self, path):
        saved = torch.load(path, map_location="cpu", weights_only=False)
        self.model = CurveFormer(**saved["config"], pretrained=False)
        self.model.load_state_dict(saved["ema"])
        self.model.eval().cuda().requires_grad_(False)
        self.q = None
        self.model.norm.register_forward_hook(lambda m, i, o: setattr(self, "q", o))

    @torch.no_grad()
    def __call__(self, x, real):
        """-> per image: q (Q,dim), exists, quality logits (Q), mask probabilities (Q,H,W), ink probabilities (H,W)."""
        with torch.autocast("cuda"):
            outputs, pixels, ink = self.model(x, real, all_layers=False)
        exists, quality, _, emb = outputs[-1]
        out = []
        for i in range(len(x)):
            masks = self.model.render(emb[i].float(), pixels[i].float()).sigmoid()
            out.append((self.q[i].float(), exists[i].float(), quality[i].float(), masks, ink[i, 0].float().sigmoid()))
        return out


def targets(masks, gt, valid):
    """F target and loss weight of every query. masks Q,H,W prob; gt G,H,W float; valid H,W float."""
    hard = (masks > .5).float()
    inside = (hard * valid).sum((1, 2))
    weight = torch.ones(len(masks), device=masks.device)
    weight[(hard.sum((1, 2)) > 5) & (inside < 6)] = 0
    target = torch.zeros_like(weight)
    if len(gt):
        hard = hard * valid
        gt = gt * valid
        pool = lambda t: F.max_pool2d(t[None], 5, 1, 2)[0]
        recall = (pool(hard).flatten(1) @ gt.flatten(1).T) / gt.sum((1, 2)).clamp_min(1)[None]
        precision = (hard.flatten(1) @ pool(gt).flatten(1).T) / hard.sum((1, 2)).clamp_min(1)[:, None]
        f = 2 * recall * precision / (recall + precision + 1e-6)
        rows, cols = linear_sum_assignment(-f.cpu().numpy())
        rows, cols = torch.as_tensor(rows, device=f.device), torch.as_tensor(cols, device=f.device)
        value = f[rows, cols]
        target[rows] = torch.where(value >= .5, value, torch.zeros_like(value))
    return target, weight


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights")
    parser.add_argument("out")
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=99)
    args = parser.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    frozen = Frozen(args.weights)
    head = Head(frozen.model.config["dim"]).cuda()
    optim = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=.05)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optim, lambda s: min(1, (s + 1) / 500) * (.02 + .98 * .5 * (1 + math.cos(math.pi * min(1, s / args.steps)))))
    data = Windows(args.steps * args.batch, None, args.seed)
    data.seed = args.seed
    loader = DataLoader(data, batch_size=args.batch, num_workers=6, collate_fn=collate, pin_memory=True,
                        persistent_workers=True, prefetch_factor=4)
    start, running, step = time.monotonic(), 0., 0
    for batch, gts, zones, real in loader:
        if step >= args.steps:
            break
        step += 1
        x = batch.cuda(non_blocking=True).permute(0, 3, 1, 2).contiguous()
        try:
            outs = frozen(x, real.cuda(non_blocking=True))
            qs, evs, ts, ws = [], [], [], []
            for (q, e, ql, masks, ink), gt, zone in zip(outs, gts, zones):
                h, w = zone.shape
                masks, ink = masks[:, :h, :w], ink[:h, :w]
                t, wt = targets(masks, gt.cuda().float(), zone.cuda().float())
                qs.append(q); evs.append(evidence(e, ql, masks, ink)); ts.append(t); ws.append(wt)
            logits = head(torch.stack(qs), torch.stack(evs))
            t, wt = torch.stack(ts), torch.stack(ws)
            loss = (F.binary_cross_entropy_with_logits(logits, t, reduction="none") * wt).sum() / wt.sum().clamp_min(1)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            print("out of memory, batch skipped", flush=True)
            continue
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        optim.step()
        schedule.step()
        running += loss.item()
        if step % 50 == 0:
            print(f"step {step}/{args.steps} loss {running/50:.4f} {step*args.batch/(time.monotonic()-start):.2f} windows/s", flush=True)
            running = 0.
        if step % 1000 == 0 or step == args.steps:
            torch.save({"head": head.state_dict(), "step": step, "weights": args.weights}, args.out)
            if step % 5000 == 0:
                torch.save({"head": head.state_dict(), "step": step, "weights": args.weights}, f"{args.out}.{step}")


if __name__ == "__main__":
    main()
