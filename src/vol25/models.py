"""Small sequence classifiers with a common backward-looking 32-minute input."""

import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .core import atomic

SEQUENCE = ["cnn", "tcn", "lstm", "gru", "transformer", "patchtst", "tft", "mamba"]
FUSION = ["concat", "weighted", "branches", "cross"]
METHODS = SEQUENCE + FUSION


class CausalConv(nn.Conv1d):
    def forward(self, x):
        n = (self.kernel_size[0] - 1) * self.dilation[0]
        return super().forward(F.pad(x, (n, 0)))


class GatedResidual(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.transform = nn.Sequential(nn.Linear(d, d), nn.ELU(), nn.Linear(d, d * 2), nn.GLU())
        self.norm = nn.LayerNorm(d)

    def forward(self, x):
        return self.norm(x + self.transform(x))


class TemporalFusion(nn.Module):
    """Variable selection, gated recurrent processing and shared-value temporal attention."""

    def __init__(self, d):
        super().__init__()
        self.select = nn.Sequential(nn.Linear(35, d), GatedResidual(d), nn.Linear(d, 35))
        self.slopes = nn.Parameter(torch.randn(35, d) * 0.2)
        self.offsets = nn.Parameter(torch.randn(35, d) * 0.1)
        self.lstm = nn.LSTM(d, d, batch_first=True)
        self.gate = nn.Sequential(nn.Linear(d, 2 * d), nn.GLU())
        self.enrich = GatedResidual(d)
        self.qk = nn.Linear(d, 2 * d)
        self.value = nn.Linear(d, d)
        self.post = GatedResidual(d)

    def forward(self, x):
        v = torch.tanh(x.unsqueeze(-1) * self.slopes + self.offsets)
        selected = (self.select(x).softmax(-1).unsqueeze(-1) * v).sum(-2)
        z = self.enrich(selected + self.gate(self.lstm(selected)[0]))
        b, t, d = z.shape
        q, k = self.qk(z).reshape(b, t, 2, 4, d // 4).unbind(2)
        att = (
            q[
                :,
                -1:,
            ]
            * k
        ).sum(-1) / math.sqrt(d // 4)
        context = (att.softmax(1).mean(-1, keepdim=True) * self.value(z)).sum(1)
        return self.post(context + z[:, -1])


class SelectiveState(nn.Module):
    """Input-dependent positive steps and B,C with diagonal negative continuous dynamics."""

    def __init__(self, d, states=4):
        super().__init__()
        self.inp = nn.Linear(35, d * 2)
        self.conv = CausalConv(d, d, 4, groups=d)
        self.mix = nn.Linear(d, d + states * 2)
        self.log_a = nn.Parameter(torch.arange(1, states + 1.0).log().repeat(d, 1))
        self.skip = nn.Parameter(torch.ones(d))
        self.states = states

    def forward(self, x):
        u, g = self.inp(x).chunk(2, -1)
        u = F.silu(self.conv(u.transpose(1, 2)).transpose(1, 2))
        d = u.size(-1)
        dt, b, c = self.mix(u).split([d, self.states, self.states], -1)
        dt = F.softplus(dt - 2).unsqueeze(-1)
        # Prefix scan in log space. The last state suffices for a one-block classifier.
        log_a = -dt * self.log_a.exp()
        suffix = log_a.flip(1).cumsum(1).flip(1) - log_a
        h = (suffix.exp() * dt * b.unsqueeze(-2) * u.unsqueeze(-1)).sum(1)
        return ((h * c[:, -1, None, :]).sum(-1) + self.skip * u[:, -1]) * F.silu(g[:, -1])


class Fusion(nn.Module):
    def __init__(self, name, d):
        super().__init__()
        self.name = name
        self.encoders = nn.ModuleList(
            [
                nn.Sequential(CausalConv(7, d, k), nn.SiLU(), CausalConv(d, d, 3))
                if name == "branches"
                else nn.GRU(7, d, batch_first=True)
                for k in (2, 3, 5, 7, 9)
            ]
        )
        if name in ("concat", "branches"):
            self.merge = nn.Linear(d * 5, d)
        elif name == "weighted":
            self.weights = nn.Linear(d + 1, 1)
        else:
            self.attn = nn.MultiheadAttention(d, 4, batch_first=True)
            self.query = nn.Parameter(torch.randn(1, 1, d))

    def forward(self, x):
        z = []
        for i, enc in enumerate(self.encoders):
            s = x[:, :, i]
            z.append(enc(s.transpose(1, 2))[:, :, -1] if self.name == "branches" else enc(s)[0][:, -1])
        mask = x[:, -1, :, 5] < 0.5
        z = torch.stack(z, 1).masked_fill(mask.unsqueeze(-1), 0)
        if self.name in ("concat", "branches"):
            return self.merge(z.flatten(1))
        if self.name == "weighted":
            score = self.weights(torch.cat((z, x[:, -1, :, 6:]), -1)).squeeze(-1)
            return (score.masked_fill(mask, -1e4).softmax(1).unsqueeze(-1) * z).sum(1)
        mask = mask & ~mask.all(1, keepdim=True)
        return self.attn(
            self.query.expand(len(x), -1, -1), z, z, key_padding_mask=mask, need_weights=False
        )[0][:, 0]


class Model(nn.Module):
    def __init__(self, name, d=32):
        super().__init__()
        self.name = name
        if name in FUSION:
            self.body = Fusion(name, d)
        elif name == "cnn":
            self.filters = nn.ModuleList([CausalConv(35, d, k) for k in (3, 7, 15)])
            self.mix = nn.Linear(3 * d, d)
        elif name == "tcn":
            self.start = nn.Conv1d(35, d, 1)
            self.blocks = nn.ModuleList(
                [
                    nn.Sequential(
                        CausalConv(d, d, 3, dilation=i), nn.GELU(), CausalConv(d, d, 3, dilation=i)
                    )
                    for i in [1, 2, 4, 8]
                ]
            )
        elif name in ("lstm", "gru"):
            self.body = (nn.LSTM if name == "lstm" else nn.GRU)(35, d, batch_first=True)
        elif name in ("transformer", "patchtst"):
            patch = name == "patchtst"
            self.project = nn.Linear(8 if patch else 35, d)
            self.positions = nn.Parameter(torch.randn(1, 7 if patch else 32, d) * 0.02)
            self.body = nn.TransformerEncoderLayer(
                d, 4, 2 * d, dropout=0.05, batch_first=True, activation="gelu"
            )
            if patch:
                self.readout = nn.Linear(35 * d, d)
        elif name == "tft":
            self.body = TemporalFusion(d)
        elif name == "mamba":
            self.body = SelectiveState(d)
        else:
            raise KeyError(name)
        self.output = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 3))

    def forward(self, batch):
        x = batch.flatten(2)
        if self.name in FUSION:
            z = self.body(batch)
        elif self.name == "cnn":
            z = self.mix(torch.cat([F.relu(f(x.transpose(1, 2))).amax(2) for f in self.filters], 1))
        elif self.name == "tcn":
            z = self.start(x.transpose(1, 2))
            for b in self.blocks:
                z = F.relu(z + b(z))
            z = z[:, :, -1]
        elif self.name == "patchtst":
            patches = x.transpose(1, 2).unfold(-1, 8, 4).reshape(-1, 7, 8)
            z = self.body(self.project(patches) + self.positions).mean(1)
            z = self.readout(z.reshape(len(x), -1))
        elif self.name == "transformer":
            z = self.body(self.project(x) + self.positions)[:, -1]
        elif self.name in ("gru", "lstm"):
            z = self.body(x)[0][:, -1]
        else:
            z = self.body(x)
        return self.output(z)


def train_network(
    name,
    x,
    y,
    train,
    infer,
    out,
    device,
    seed,
    epochs,
    batch_size,
    drop=None,
    accumulation=1,
    digest=None,
):
    torch.manual_seed(seed)
    model = Model(name).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    X = torch.tensor(x, device=device)
    if drop is not None:
        X[:, :, drop] = 0
    Y = torch.tensor(y, dtype=torch.long, device=device)
    ids = torch.tensor(train, device=device)
    pred = torch.tensor(infer, device=device)
    path = Path(out) / "weights.pt"
    start = 0
    config = {
        "name": name,
        "digest": digest,
        "drop": drop,
        "epochs": epochs,
        "seed": seed,
        "batch_size": batch_size,
        "accumulation": accumulation,
    }

    def restore():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["config"] != config:
            return 0
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        schedule.load_state_dict(state["schedule"])
        torch.set_rng_state(state["rng"])
        if X.is_cuda:
            torch.cuda.set_rng_state(state["gpu"])
        return state["epoch"]

    if path.exists():
        start = restore()
    for epoch in range(start, epochs):
        model.train()
        losses = []
        for group in ids[torch.randperm(len(ids), device=device)].split(batch_size * accumulation):
            opt.zero_grad(set_to_none=True)
            for idx in group.split(batch_size):
                loss = F.cross_entropy(model(X[idx]), Y[idx], reduction="sum") / len(group)
                loss.backward()
                losses.append(loss.detach() * len(group))
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        schedule.step()
        state = {
            "model": model.state_dict(),
            "opt": opt.state_dict(),
            "schedule": schedule.state_dict(),
            "epoch": epoch + 1,
            "config": config,
            "rng": torch.get_rng_state(),
            "gpu": torch.cuda.get_rng_state() if X.is_cuda else None,
            "train_loss": float(torch.stack(losses).sum() / len(ids)),
        }
        atomic(path, lambda tmp, state=state: torch.save(state, tmp))
    model.eval()
    with torch.no_grad():
        ref = model(X[pred[:16]])
        model = Model(name).to(device)
        restore()
        model.eval()
        torch.testing.assert_close(ref, model(X[pred[:16]]))
        return torch.cat([model(X[idx]).softmax(-1) for idx in pred.split(batch_size)]).cpu().numpy()
