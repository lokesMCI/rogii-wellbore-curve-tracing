"""Query-based curve instance model: U-Net pixel embedding and a small masked-attention decoder."""
import math
import os

import torch
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F

from network import block

QUERIES = 24
NEGATIVE = float(os.environ.get("NEGATIVE", .1))  # weight of unmatched queries in the score loss
EMBED = 32
DIM = 192


def position(h, w, dim, device):
    y = torch.arange(h, device=device, dtype=torch.float32)[:, None].expand(h, w)
    x = torch.arange(w, device=device, dtype=torch.float32)[None].expand(h, w)
    freq = torch.exp(torch.arange(0, dim // 4, device=device) * (-math.log(1000.0) / (dim // 4)))
    parts = [f(v[..., None] * freq) for v in (y, x) for f in (torch.sin, torch.cos)]
    return torch.cat(parts, -1).reshape(h * w, dim)


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.cross = nn.MultiheadAttention(DIM, 8, batch_first=True)
        self.own = nn.MultiheadAttention(DIM, 8, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(DIM, DIM * 4), nn.GELU(), nn.Linear(DIM * 4, DIM))
        self.norms = nn.ModuleList(nn.LayerNorm(DIM) for _ in range(3))

    def forward(self, q, memory, pos, blocked):
        q = self.norms[0](q + self.cross(q, memory + pos, memory, attn_mask=blocked, need_weights=False)[0])
        q = self.norms[1](q + self.own(q, q, q, need_weights=False)[0])
        return self.norms[2](q + self.ffn(q))


class InstNet(nn.Module):
    def __init__(self, base=32, layers=5):
        super().__init__()
        widths = [base * m for m in (1, 2, 4, 6, 8)]
        self.down = nn.ModuleList(block(a, b) for a, b in zip([3] + widths, widths))
        self.up = nn.ModuleList(block(widths[i + 1] + widths[i], widths[i]) for i in range(3, -1, -1))
        self.pixel = nn.Conv2d(widths[0], EMBED, 1)
        self.ink = nn.Conv2d(widths[0], 1, 1)
        self.memory = nn.ModuleList(nn.Conv2d(c, DIM, 1) for c in (widths[4], widths[3]))
        self.level = nn.Parameter(torch.zeros(2, DIM))
        self.query = nn.Embedding(QUERIES, DIM)
        self.layers = nn.ModuleList(Layer() for _ in range(layers))
        self.norm = nn.LayerNorm(DIM)
        self.score = nn.Linear(DIM, 1)
        self.mask = nn.Sequential(nn.Linear(DIM, DIM), nn.GELU(), nn.Linear(DIM, DIM), nn.GELU(), nn.Linear(DIM, EMBED + 1))

    def heads(self, q, pixels):
        q = self.norm(q)
        emb = self.mask(q)
        masks = torch.einsum("bqc,bchw->bqhw", emb[..., :-1], pixels) + emb[..., -1][..., None, None]
        return self.score(q).squeeze(-1), masks

    def forward(self, x, all_layers=True):
        features = []
        for i, layer in enumerate(self.down):
            if i:
                x = F.max_pool2d(x, 2)
            x = layer(x)
            features.append(x)
        coarse = [features[4], None]
        for i, (layer, skip) in enumerate(zip(self.up, reversed(features[:-1]))):
            x = layer(torch.cat([F.interpolate(x, scale_factor=2), skip], dim=1))
            if i == 0:
                coarse[1] = x
        pixels = self.pixel(x)
        memory, pos, shapes = [], [], []
        for i, (conv, f) in enumerate(zip(self.memory, coarse)):
            m = conv(f)
            shapes.append(m.shape[-2:])
            memory.append(m.flatten(2).transpose(1, 2) + self.level[i])
            pos.append(position(*m.shape[-2:], DIM, m.device).to(m.dtype))
        q = self.query.weight[None].expand(len(x), -1, -1)
        outputs = [self.heads(q, pixels)]
        for i, layer in enumerate(self.layers):
            level = i % 2
            with torch.no_grad():
                near = F.adaptive_max_pool2d(outputs[-1][1], shapes[level]).flatten(2) < 0
                near &= ~near.all(-1, keepdim=True)
                blocked = near.repeat_interleave(8, 0)
            q = layer(q, memory[level], pos[level], blocked)
            outputs.append(self.heads(q, pixels))
        return (outputs if all_layers else outputs[-1:]), self.ink(x)


def match_loss(scores, masks, target, valid):
    """One image, one decoder layer. masks Q,H,W logits. target G,H,W bool. valid H,W bool."""
    masks = masks.float()
    v = valid.flatten().float()
    logits = masks.flatten(1)
    prob = logits.sigmoid() * v
    area = prob.sum(1)
    hard = ((logits > 0) * v).sum(1)
    total = (logits > 0).sum(1)
    weight = torch.full_like(scores, NEGATIVE, dtype=torch.float32)
    weight[(total > 20) & (hard < .5 * total)] = 0  # traces outside the labelled zone carry no class signal
    labels = torch.zeros_like(weight)
    loss_mask = masks.sum() * 0
    if len(target):
        gt = target.flatten(1).float() * v
        inter = prob @ gt.T
        dice = 1 - (2 * inter + 1) / (area[:, None] + gt.sum(1)[None] + 1)
        soft = (F.softplus(logits) * v).sum(1)
        bce = (soft[:, None] - logits @ gt.T) / v.sum().clamp_min(1)
        cost = 5 * dice + 200 * bce - 2 * scores.float().sigmoid()[:, None]
        rows, cols = linear_sum_assignment(cost.detach().cpu().numpy())
        loss_mask = (5 * dice[rows, cols] + 200 * bce[rows, cols]).sum() / len(target)
        labels[rows] = 1
        weight[rows] = 1
    loss_class = (F.binary_cross_entropy_with_logits(scores.float(), labels, reduction="none") * weight).sum() / weight.sum().clamp_min(1)
    return loss_mask + 2 * loss_class


def objective(outputs, ink, targets, valids):
    loss = 0
    for i, (target, valid) in enumerate(zip(targets, valids)):
        for scores, masks in outputs:
            h, w = valid.shape
            loss = loss + match_loss(scores[i], masks[i, :, :h, :w], target, valid)
        logit = ink[i, 0, :valid.shape[0], :valid.shape[1]].float()
        union = target.any(0).float() if len(target) else torch.zeros_like(logit)
        v = valid.float()
        pixel = F.binary_cross_entropy_with_logits(logit, union, reduction="none") * v * (1 + 3 * union)
        p = logit.sigmoid() * v
        loss = loss + pixel.sum() / v.sum().clamp_min(1) + 1 - (2 * (p * union).sum() + 1) / (p.sum() + (union * v).sum() + 1)
    return loss / len(targets)
