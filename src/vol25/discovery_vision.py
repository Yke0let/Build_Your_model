"""Chandeliers OHLC sans métadonnées ni information postérieure à la fenêtre."""

import torch
from torch import nn
from torch.nn import functional as F

VISION = ("resnet", "efficientnet", "vit", "convlstm", "yolo")


def candles(prices, size=32, mask=None):
    """Canaux corps haussier, corps baissier, mèches. Normalisation par image."""
    op, hi, lo, cl = prices.unbind(-1)
    if mask is None:
        mask = torch.ones_like(lo, dtype=torch.bool)
    bottom = lo.masked_fill(~mask, torch.inf).amin(1, keepdim=True)
    top = hi.masked_fill(~mask, -torch.inf).amax(1, keepdim=True)
    bottom = torch.where(mask.any(1, keepdim=True), bottom, 0.0)
    height = (top - bottom).clamp_min(1e-6)
    normalized = (prices - bottom[..., None]) / height[..., None]
    normalized = normalized.masked_fill(~mask[..., None], 0.0)
    o, h, l, c = ((size - 1) * (1 - normalized)).round().unbind(-1)
    pixels = torch.arange(size, device=prices.device)[None, :, None]
    body = (pixels >= torch.minimum(o, c)[:, None]) & (pixels <= torch.maximum(o, c)[:, None])
    wick = (pixels >= h[:, None]) & (pixels <= l[:, None])
    bull = (cl >= op)[:, None]
    image = torch.stack([body & bull, body & ~bull, wick], dim=1).float()
    return image * mask[:, None, None, :], normalized


def annotate(prices, grid=4, mask=None):
    """Rupture du haut/bas précédent par un corps d'au moins 60 % de l'étendue."""
    op, hi, lo, cl = prices.unbind(-1)
    width = op.size(1)
    long = (cl > op) & (cl > hi.roll(1, 1))
    short = (cl < op) & (cl < lo.roll(1, 1))
    obj = (long | short) & ((cl - op).abs() >= 0.6 * (hi - lo))
    if mask is not None:
        obj &= mask & mask.roll(1, 1)
    obj[:, 0] = False
    xc = (torch.arange(width, device=prices.device)[None, :] + 0.5) / width
    xc = xc.expand_as(op)
    yc = 1 - (lo + hi) * 0.5
    col = (xc * grid).floor().clamp(0, grid - 1)
    row = (yc * grid).floor().clamp(0, grid - 1)
    cell = (row * grid + col).long()
    # Une ancre par case. La plus grande étendue l'emporte en cas de collision.
    winner = torch.where(
        (cell[:, :, None] == torch.arange(grid**2, device=op.device)) & obj[:, :, None],
        (hi - lo)[:, :, None],
        -1.0,
    ).argmax(1)
    boxes = torch.stack(
        [
            obj.float(),
            xc * grid - col,
            yc * grid - row,
            torch.full_like(xc, 1 / width),
            (hi - lo).clamp_min(1 / width),
            long.float(),
        ],
        -1,
    )
    targets = boxes.gather(1, winner[:, :, None].expand(-1, -1, 6))
    return targets.view(-1, grid, grid, 6)


def localization_loss(raw, target):
    active = target[..., 0]
    conf = F.binary_cross_entropy_with_logits(raw[..., 0], active)
    direction = F.binary_cross_entropy_with_logits(raw[..., 5], target[..., 5], reduction="none")
    box = (raw[..., 1:5].sigmoid() - target[..., 1:5]).square().sum(-1)
    return conf + ((direction + 5 * box) * active).sum() / active.sum().clamp_min(1)


def localize(raw, target):
    """IoU et vraies détections directionnelles au seuil 0,5 dans la case annotée."""
    pred = raw.sigmoid()
    scale = target.size(1)
    delta = (pred[..., 1:3] - target[..., 1:3]).abs() / scale
    pw, tw = pred[..., 3:5], target[..., 3:5]
    inter = torch.minimum((pw + tw) * 0.5 - delta, torch.minimum(pw, tw)).clamp_min(0).prod(-1)
    iou = inter / (pw.prod(-1) + tw.prod(-1) - inter).clamp_min(1e-8)
    wanted, found = target[..., 0].bool(), pred[..., 0] >= 0.5
    accurate = wanted & found & (iou >= 0.5) & ((pred[..., 5] >= 0.5) == target[..., 5].bool())
    return torch.stack([wanted.sum(), found.sum(), accurate.sum(), (iou * wanted).sum()])


class Residual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(4, channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.GroupNorm(4, channels),
        )

    def forward(self, x):
        return F.relu(x + self.block(x))


class MBConv(nn.Module):
    def __init__(self, channels):
        super().__init__()
        width = channels * 3
        self.expand = nn.Sequential(
            nn.Conv2d(channels, width, 1),
            nn.GroupNorm(4, width),
            nn.SiLU(),
            nn.Conv2d(width, width, 3, padding=1, groups=width),
            nn.GroupNorm(4, width),
            nn.SiLU(),
        )
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(width, channels // 2, 1),
            nn.SiLU(),
            nn.Conv2d(channels // 2, width, 1),
            nn.Sigmoid(),
        )
        self.project = nn.Sequential(nn.Conv2d(width, channels, 1), nn.GroupNorm(4, channels))

    def forward(self, x):
        h = self.expand(x)
        return x + self.project(h * self.se(h))


class Vision(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name
        if name == "vit":
            self.patch = nn.Conv2d(3, 32, kernel_size=4, stride=4)
            self.position = nn.Parameter(torch.randn(1, 64, 32) * 0.02)
            self.encoder = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(32, 4, 64, 0.1, batch_first=True),
                2,
                enable_nested_tensor=False,
            )
        elif name == "convlstm":
            self.stem = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1, stride=2), nn.SiLU())
            self.gates = nn.Conv2d(32, 64, 3, padding=1)
        elif name == "yolo":
            self.encoder = nn.Sequential(
                nn.Conv2d(3, 16, 3, padding=1),
                nn.SiLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(16, 32, 3, padding=1),
                nn.SiLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 32, 3, padding=1),
                nn.SiLU(),
                nn.MaxPool2d(2),
            )
            self.loc = nn.Conv2d(32, 6, 1)
        else:
            block = Residual if name == "resnet" else MBConv
            self.encoder = nn.Sequential(
                nn.Conv2d(3, 16, 3, stride=2, padding=1),
                nn.SiLU(),
                block(16),
                nn.Conv2d(16, 32, 3, stride=2, padding=1),
                nn.SiLU(),
                block(32),
            )
        self.classifier = nn.Linear(16 if name == "convlstm" else 32, 3)

    def forward(self, x):
        prices = x[:, :, 0, :4]
        mask = x[:, :, 0, 5] > 0.5
        aux = None
        if self.name == "convlstm":
            # Quatre images successives de huit barres. Échelle propre à chaque image.
            images, _ = candles(prices.reshape(-1, 8, 4), mask=mask.reshape(-1, 8))
            features = self.stem(images).reshape(len(x), 4, 16, 16, 4)
            h = c = torch.zeros_like(features[:, 0])
            for v in features.unbind(1):
                i, f, o, g = self.gates(torch.cat([v, h], dim=1)).chunk(4, 1)
                c = f.sigmoid() * c + i.sigmoid() * g.tanh()
                h = o.sigmoid() * c.tanh()
            rep = h.mean((2, 3))
        else:
            image, normalized = candles(prices, mask=mask)
            if self.name == "vit":
                patches = self.patch(image).flatten(2).transpose(1, 2)
                rep = self.encoder(patches + self.position).mean(1)
            else:
                maps = self.encoder(image)
                if self.name == "yolo":
                    aux = (self.loc(maps).permute(0, 2, 3, 1), annotate(normalized, mask=mask))
                rep = maps.mean((2, 3))
        return self.classifier(rep), aux
