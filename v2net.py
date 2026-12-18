"""v2 curve instance model: pretrained ConvNeXt encoder, U-Net decoder to input size, masked-attention queries.

Each query yields a mask, an exists score and a quality score (predicted metric-style F of its mask).
"""
import math

import timm
import torch
from scipy.optimize import linear_sum_assignment
from torch import nn
from torch.nn import functional as F

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def gblock(a, b, stride=1):
    return nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.GroupNorm(8, b), nn.GELU(),
                         nn.Conv2d(b, b, 3, 1, 1, bias=False), nn.GroupNorm(8, b), nn.GELU())


def single(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, 1, 1, bias=False), nn.GroupNorm(8, b), nn.GELU())


def position(h, w, dim, device):
    y = torch.arange(h, device=device, dtype=torch.float32)[:, None].expand(h, w)
    x = torch.arange(w, device=device, dtype=torch.float32)[None].expand(h, w)
    freq = torch.exp(torch.arange(0, dim // 4, device=device) * (-math.log(1000.0) / (dim // 4)))
    parts = [f(v[..., None] * freq) for v in (y, x) for f in (torch.sin, torch.cos)]
    return torch.cat(parts, -1).reshape(h * w, dim)


class Layer(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.cross = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.own = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))
        self.norms = nn.ModuleList(nn.LayerNorm(dim) for _ in range(3))

    def forward(self, q, memory, pos, blocked):
        q = self.norms[0](q + self.cross(q, memory + pos, memory, attn_mask=blocked, need_weights=False)[0])
        q = self.norms[1](q + self.own(q, q, q, need_weights=False)[0])
        return self.norms[2](q + self.ffn(q))


class CurveFormer(nn.Module):
    def __init__(self, encoder="convnext_tiny.in12k_ft_in1k", queries=64, dim=256, layers=6, embed=64, width=160,
                 pretrained=True):
        super().__init__()
        self.config = dict(encoder=encoder, queries=queries, dim=dim, layers=layers, embed=embed, width=width)
        self.encoder = timm.create_model(encoder, pretrained=pretrained, features_only=True, drop_path_rate=.1)
        channels = self.encoder.feature_info.channels()
        self.lateral = nn.ModuleList(nn.Conv2d(c, width, 1) for c in channels)
        self.smooth = nn.ModuleList(gblock(width, width) for _ in range(3))  # strides 16, 8, 4
        self.fine1 = single(3, 16)             # full-size branch so 1-2 px lines survive
        self.fine2 = gblock(16, 48, stride=2)
        self.up2 = gblock(width + 48, 96)
        self.up1 = nn.Sequential(nn.Conv2d(96 + 16, 48, 1, bias=False), nn.GroupNorm(8, 48), nn.GELU(), single(48, 48))
        self.pixel = nn.Conv2d(48, embed, 1)
        self.pixel2 = nn.Conv2d(96, embed, 1)  # stride-2 embedding: matching of the last layer
        self.pixel4 = nn.Conv2d(width, embed, 1)  # stride-4 embedding: intermediate-layer masks
        self.ink = nn.Conv2d(48, 1, 1)
        self.memory = nn.ModuleList(nn.Conv2d(width, dim, 1) for _ in range(2))  # strides 16 and 8
        self.level = nn.Parameter(torch.zeros(2, dim))
        self.query = nn.Embedding(queries, dim)
        self.layers = nn.ModuleList(Layer(dim, 8) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)
        self.exists = nn.Linear(dim, 1)
        self.quality = nn.Linear(dim, 1)
        self.mask = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, embed + 1))
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1), persistent=False)

    def heads(self, q, pixels):
        q = self.norm(q)
        emb = self.mask(q)
        masks = torch.einsum("bqc,bchw->bqhw", emb[..., :-1], pixels) + emb[..., -1][..., None, None]
        return self.exists(q).squeeze(-1), self.quality(q).squeeze(-1), masks, emb

    @staticmethod
    def render(emb, pixels):
        """Masks at input size for the chosen queries. emb: N,E+1. pixels: E,H,W."""
        return torch.einsum("qc,chw->qhw", emb[..., :-1], pixels) + emb[..., -1][..., None, None]

    def forward(self, image, valid=None, all_layers=True):
        """image: B,3,H,W in [0,1] with H and W multiples of 32. valid: B,H,W bool of real (unpadded) pixels."""
        x = (image - self.mean) / self.std
        f1 = self.fine1(x)
        f2 = self.fine2(f1)
        feats = self.encoder(x)
        y = self.lateral[3](feats[3])
        pyramid = []
        for i, smooth in zip((2, 1, 0), self.smooth):
            y = smooth(self.lateral[i](feats[i]) + F.interpolate(y, size=feats[i].shape[-2:], mode="nearest"))
            pyramid.append(y)
        quarter = self.pixel4(y)
        y = self.up2(torch.cat([F.interpolate(y, size=f2.shape[-2:], mode="bilinear", align_corners=False), f2], 1))
        half = self.pixel2(y)
        y = self.up1(torch.cat([F.interpolate(y, size=f1.shape[-2:], mode="bilinear", align_corners=False), f1], 1))
        full = self.pixel(y)
        memory, pos, shapes, pads = [], [], [], []
        for i, conv in enumerate(self.memory):
            m = conv(pyramid[i])
            shapes.append(m.shape[-2:])
            memory.append(m.flatten(2).transpose(1, 2) + self.level[i])
            pos.append(position(*m.shape[-2:], m.shape[1], m.device).to(m.dtype))
            if valid is None:
                pads.append(None)
            else:
                pads.append(F.adaptive_max_pool2d(valid[:, None].float(), shapes[-1]).flatten(1) < .5)
        q = self.query.weight[None].expand(len(x), -1, -1)
        outputs = [self.heads(q, quarter)]
        for i, layer in enumerate(self.layers):
            level = i % 2
            with torch.no_grad():
                near = F.adaptive_max_pool2d(outputs[-1][2], shapes[level]).flatten(2) < 0
                if pads[level] is not None:
                    pad = pads[level][:, None].expand_as(near)
                    near = torch.where((near | pad).all(-1, keepdim=True), pad, near | pad)
                else:
                    near &= ~near.all(-1, keepdim=True)
                blocked = near.repeat_interleave(layer.heads, 0)
            q = layer(q, memory[level], pos[level], blocked)
            outputs.append(self.heads(q, half if i == len(self.layers) - 1 else quarter))
        return (outputs if all_layers else outputs[-1:]), full, self.ink(y)


def metric_f(logits, gt, v):
    """Metric-style F (4 native px tolerance) of each mask against its matched curve. logits, gt: N,H,W."""
    hard = (logits > 0).float() * v
    pool = lambda t: F.max_pool2d(t[None], 5, 1, 2)[0]
    recall = (pool(hard) * gt).sum((1, 2)) / gt.sum((1, 2)).clamp_min(1)
    precision = (hard * pool(gt)).sum((1, 2)) / hard.sum((1, 2)).clamp_min(1)
    return 2 * recall * precision / (recall + precision + 1e-6)


def mask_cost(logits, gt, v):
    """Dice and BCE between every mask (Q,N logits) and every curve (G,N), over valid pixels v (N)."""
    prob = logits.sigmoid() * v
    inter = prob @ gt.T
    dice = 1 - (2 * inter + 1) / (prob.sum(1)[:, None] + gt.sum(1)[None] + 1)
    soft = (F.softplus(logits) * v).sum(1)
    bce = (soft[:, None] - logits @ gt.T) / v.sum().clamp_min(1)
    return dice, bce


def match_loss(exists, quality, masks, emb, target, valid, negative, fine=None):
    """One image, one decoder layer, matched at stride 2. masks Q,h,w logits. target G,h,w float. valid h,w float.
    fine = (pixels E,H,W; target G,H,W; valid H,W) adds the input-size mask and quality losses of the last layer."""
    v = valid.flatten()
    logits = masks.float().flatten(1)
    positive = logits > 0
    hard = (positive * v).sum(1)
    total = positive.sum(1)
    weight = torch.full_like(exists, negative, dtype=torch.float32)
    weight[(total > 5) & (hard < 6)] = 0  # traces wholly outside the labelled zone carry no class signal
    labels = torch.zeros_like(weight)
    loss = logits.sum() * 0
    if len(target):
        dice, bce = mask_cost(logits, target.flatten(1) * v, v)
        cost = 5 * dice + 200 * bce - 2 * exists.float().sigmoid()[:, None]
        rows, cols = linear_sum_assignment(cost.detach().cpu().numpy())
        loss = (5 * dice[rows, cols] + 200 * bce[rows, cols]).sum() / len(target)
        labels[rows] = 1
        weight[rows] = 1
        if fine is not None:
            pixels, big, big_valid = fine
            sharp = CurveFormer.render(emb[rows].float(), pixels.float())
            bv = big_valid.flatten()
            gt = big[cols] * big_valid
            logit = sharp.flatten(1)
            prob = logit.sigmoid() * bv
            flat = gt.flatten(1)
            d = 1 - (2 * (prob * flat).sum(1) + 1) / (prob.sum(1) + flat.sum(1) + 1)
            b = ((F.softplus(logit) * bv).sum(1) - (logit * flat).sum(1)) / bv.sum().clamp_min(1)
            loss = loss + (5 * d + 200 * b).sum() / len(target)
            with torch.no_grad():
                f = metric_f(sharp, gt, big_valid)
            loss = loss + F.binary_cross_entropy_with_logits(quality.float()[rows], f)
    loss_class = (F.binary_cross_entropy_with_logits(exists.float(), labels, reduction="none") * weight).sum() / weight.sum().clamp_min(1)
    return loss + 2 * loss_class


def objective(outputs, pixels, ink, targets, valids, negative=.5):
    """targets: list of G,H,W bool at input size. valids: list of H,W bool (annotated zone and real pixels)."""
    loss = 0
    for i, (target, valid) in enumerate(zip(targets, valids)):
        h, w = valid.shape
        target, valid = target.float(), valid.float()
        small = {}
        for s in (2, 4):
            small[s] = ((F.max_pool2d(target[None], s)[0] if len(target) else target[:, ::s, ::s]),
                        F.avg_pool2d(valid[None, None], s)[0, 0].round())
        for k, (exists, quality, masks, emb) in enumerate(outputs):
            last = k == len(outputs) - 1
            fine = (pixels[i, :, :h, :w], target, valid) if last else None
            s = 2 if last else 4
            loss = loss + match_loss(exists[i], quality[i], masks[i, :, :h // s, :w // s], emb[i], *small[s], negative, fine)
        logit = ink[i, 0, :h, :w].float()
        union = target.amax(0) if len(target) else torch.zeros_like(logit)
        pixel = F.binary_cross_entropy_with_logits(logit, union, reduction="none") * valid * (1 + 3 * union)
        p = logit.sigmoid() * valid
        loss = loss + pixel.sum() / valid.sum().clamp_min(1) + 1 - (2 * (p * union).sum() + 1) / (p.sum() + (union * valid).sum() + 1)
    return loss / len(targets)
