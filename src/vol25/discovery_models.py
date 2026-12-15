"""Encodeurs de séries entraînés localement, sans aucun poids externe."""

import torch
from torch import nn
from torch.nn import functional as F

LANGUAGE = ("bert", "gpt", "llama")
CLUSTERS = ("kmeans", "hdbscan", "gmm")
REPRESENTATIONS = ("siamese", "triplet", "ts2vec", "ae", "vae", "knn", *CLUSTERS)
SEPARATION_S = (32 + 1 + 60) * 60


class RotaryLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(32, 96, bias=False)
        self.project = nn.Linear(32, 32, bias=False)
        self.up = nn.Linear(32, 128, bias=False)
        self.down = nn.Linear(64, 32, bias=False)
        self.rms1 = nn.RMSNorm(32)
        self.rms2 = nn.RMSNorm(32)
        angles = torch.arange(32)[:, None] * 10000.0 ** (-torch.arange(0, 8, 2) / 8.0)
        self.register_buffer("cos", angles.cos())
        self.register_buffer("sin", angles.sin())

    def rotate(self, x):
        p, q = x[..., ::2], x[..., 1::2]
        return torch.stack([p * self.cos - q * self.sin, p * self.sin + q * self.cos], dim=-1).flatten(
            -2
        )

    def forward(self, x):
        q, k, v = self.qkv(self.rms1(x)).reshape(len(x), 32, 3, 4, 8).permute(2, 0, 3, 1, 4).unbind(0)
        h = F.scaled_dot_product_attention(self.rotate(q), self.rotate(k), v, is_causal=True)
        x = x + self.project(h.transpose(1, 2).reshape_as(x))
        a, b = self.up(self.rms2(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(a) * b)


class Tokens(nn.Module):
    """32 classes quantiles et un jeton de masquage. Tête auxiliaire lexicale."""

    def __init__(self, name):
        super().__init__()
        self.name = name
        self.register_buffer("edges", torch.zeros(31))
        self.embedding = nn.Embedding(33, 32)
        if name == "llama":
            self.net = nn.Sequential(RotaryLayer(), RotaryLayer(), nn.RMSNorm(32))
        else:
            self.pos = nn.Parameter(torch.randn(1, 32, 32) * 0.02)
            self.net = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(
                    32, 4, 64, activation="gelu", batch_first=True, norm_first=name == "gpt"
                ),
                2,
                enable_nested_tensor=False,
            )
            self.register_buffer("causal", torch.ones(32, 32, dtype=torch.bool).triu(1))
        self.vocab = nn.Linear(32, 32)
        self.label = nn.Linear(32, 3)

    def encode(self, index):
        h = self.embedding(index)
        if self.name == "llama":
            return self.net(h)
        return self.net(h + self.pos, mask=self.causal if self.name == "gpt" else None)

    def forward(self, x):
        tokens = torch.bucketize(x[:, :, 0, 4].contiguous(), self.edges)
        rep = self.encode(tokens)
        if self.name == "bert":
            logits = self.label(rep.mean(dim=1))
            if not self.training:
                return logits, None
            mask = torch.rand_like(tokens, dtype=torch.float) < 0.15
            masked = self.encode(tokens.masked_fill(mask, 32))
            loss = F.cross_entropy(self.vocab(masked).transpose(1, 2), tokens, reduction="none")
            return logits, (loss * mask).sum() / mask.sum().clamp_min(1)
        aux = F.cross_entropy(self.vocab(rep[:, :-1]).transpose(1, 2), tokens[:, 1:])
        return self.label(rep[:, -1]), aux


class Graph(nn.Module):
    """Échelles voisines au même instant, précédent direct et ruptures antérieures."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(7, 24)
        self.updates = nn.ModuleList([nn.Linear(4 * 24, 24) for _ in range(3)])
        adj = torch.abs(torch.arange(5)[None] - torch.arange(5)[:, None]) == 1
        self.register_buffer("adj", adj.float())
        self.head = nn.Linear(24, 3)

    @staticmethod
    def previous(h):
        return torch.cat([torch.zeros_like(h[:, :1]), h[:, :-1]], 1)

    def forward(self, x):
        mask = x[..., 5:6]
        h = self.embed(x) * mask
        broken = (x[..., 3:4] > self.previous(x[..., 1:2])) | (x[..., 3:4] < self.previous(x[..., 2:3]))
        event = broken.float() * mask * self.previous(mask)
        degree = (self.adj @ mask).clamp_min(1.0)
        den = self.previous(event.cumsum(1)).clamp_min(1.0)
        for update in self.updates:
            scales = self.adj @ h / degree
            prior = self.previous((h * event).cumsum(1)) / den
            msg = torch.cat([h, scales, self.previous(h), prior], -1)
            h = F.silu(update(msg) + h) * mask
        return self.head(h[:, -1].sum(1) / mask[:, -1].sum(1).clamp_min(1.0)), None


class Dilated(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(24, 24, 3, padding=dilation, dilation=dilation),
            nn.GELU(),
            nn.Conv1d(24, 24, 3, padding=dilation, dilation=dilation),
        )

    def forward(self, x):
        return x + self.net(x)


def _contrast(u, v):
    """InfoNCE symétrique. Dimension 1 = objets à discriminer."""
    n = u.size(1)
    z = F.normalize(torch.cat([u, v], 1), dim=-1)
    sims = z @ z.transpose(1, 2) / 0.2
    sims = sims.masked_fill(torch.eye(n * 2, device=u.device, dtype=torch.bool), -1e6)
    labels = (torch.arange(n * 2, device=u.device) + n) % (n * 2)
    return F.cross_entropy(sims.flatten(0, 1), labels.repeat(len(u)))


def hierarchy(u, v):
    total = []
    while True:
        total.append(_contrast(u.transpose(0, 1), v.transpose(0, 1)))
        if u.size(1) == 1:
            break
        total.append(_contrast(u, v))
        u, v = (F.max_pool1d(z.transpose(1, 2), 2).transpose(1, 2) for z in [u, v])
    return torch.stack(total).mean()


def metric_loss(name, rep, y, times, episodes=None):
    distance = torch.cdist(F.normalize(rep, dim=-1), F.normalize(rep, dim=-1))
    separate = (times[:, None] - times[None, :]).abs() >= SEPARATION_S
    if episodes is not None:
        separate &= (episodes[:, None] < 0) | (episodes[:, None] != episodes[None, :])
    same = y[:, None] == y[None, :]
    pos, neg = same & separate, ~same & separate
    if name == "siamese":
        return (distance.square() * pos).sum() / pos.sum().clamp_min(1) + (
            F.relu(1.0 - distance).square() * neg
        ).sum() / neg.sum().clamp_min(1)
    anchors = pos.any(1) & neg.any(1)
    hard_neg = distance.masked_fill(~neg, 10).min(1).values
    hard_pos = distance.masked_fill(~pos, -10).max(1).values
    return ((hard_pos - hard_neg + 0.3).relu() * anchors).sum() / anchors.sum().clamp_min(1)


class Representation(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.name = name
        self.inp = nn.Linear(35, 24)
        self.net = nn.Sequential(*[Dilated(d) for d in [1, 2, 4]])
        if name not in ("siamese", "triplet", "ts2vec"):
            self.decode = nn.Sequential(nn.Linear(24, 96), nn.SiLU(), nn.Linear(96, 32 * 35))
        if name == "vae":
            self.logvar = nn.Linear(24, 24)

    def sequence(self, x, view=False):
        h = self.inp(x.flatten(2))
        if view:
            h = h * (torch.rand(*x.shape[:2], 1, device=x.device) > 0.35)
        return self.net(h.transpose(1, 2)).transpose(1, 2)

    def encode(self, x):
        return self.sequence(x).amax(1)

    def objective(self, x, y, times, episodes):
        if self.name == "ts2vec":
            return hierarchy(
                self.sequence(x[:, :-4], True)[:, 4:], self.sequence(x[:, 4:], True)[:, :-4]
            )
        rep = self.encode(x)
        if self.name in ("siamese", "triplet"):
            return metric_loss(self.name, rep, y, times, episodes)
        penalty = 0.0
        if self.name == "vae":
            lv = self.logvar(rep).clamp(-10, 10)
            penalty = 0.5 * (rep.square() + lv.exp() - lv - 1).mean()
            rep = rep + torch.randn_like(rep) * torch.exp(0.5 * lv)
        return F.mse_loss(self.decode(rep), x.flatten(1)) + 0.01 * penalty
