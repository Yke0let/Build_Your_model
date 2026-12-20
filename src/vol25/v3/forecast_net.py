"""TCN partagé, attention entre unités, sorties binaires et quantiles conjoints."""

import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from vol25.core import atomic, save, sha
from vol25.data import ALL_SCALES

from .forecast_data import CLOSED, FORMING
from .forecast_math import causal_windows

N_UNITS = len(ALL_SCALES)
BATCH = 256
EPOCHS = 16
VARIANTS = ("multi", "multi_partial")


class TemporalBranches(nn.Module):
    def __init__(self, partial=False, units=N_UNITS, size=24):
        super().__init__()
        self.partial = partial
        self.units = units
        n = len(CLOSED) + len(FORMING) * partial
        self.proj = nn.Linear(n, size)
        self.emb = nn.Embedding(units, size)
        self.conv1 = nn.Conv1d(size, size, 3)
        self.conv2 = nn.Conv1d(size, size, 3, dilation=2)
        self.value = nn.Sequential(nn.Linear(size * 2, size), nn.SiLU())
        self.attn = nn.Linear(size, 1)
        self.out = nn.Sequential(nn.Linear(size, 32), nn.SiLU(), nn.Linear(32, 14))

    def forward(self, rows, omit=-1):
        x = rows if self.partial else rows[..., : len(CLOSED)]
        n, w, k, _ = x.shape
        use = x[..., len(CLOSED) - 1] > 0
        if self.partial:
            use = use | (x[..., -1] > 0)
        ids = torch.arange(k, device=x.device)
        use = use & (ids != omit)
        z = self.proj(x) * use.unsqueeze(-1)
        z = z.transpose(1, 2).reshape(n * k, w, -1).transpose(1, 2).contiguous()
        z = F.silu(self.conv1(F.pad(z, (2, 0))))
        z = F.silu(self.conv2(F.pad(z, (4, 0))))
        h = self.value(torch.cat((z[:, :, -1], z.mean(-1)), dim=1)).reshape(n, k, -1)
        h = h + self.emb(ids)[None]
        mask = use[:, -1]
        a = self.attn(h).squeeze(-1).masked_fill(~mask, -1e4).softmax(-1)
        a = a * mask
        raw = self.out((a.unsqueeze(-1) * h).sum(1)).reshape(n, 2, 7)
        # Quantiles positifs et ordonnés par construction.
        quant = F.softplus(raw[..., 1:].reshape(n, 2, 2, 3)).cumsum(-1)
        return raw[..., 0], quant, a


def targets(d):
    y = np.where(np.isin(d["status"], [0, 1, 2]), d["status"] == 1, np.nan)
    q = np.stack((d["potential"] / 16000, d["mae"] / 8000), axis=2)
    return y, q


def loss(logits, pred, y, q):
    mask = torch.isfinite(y)
    bce = (
        F.binary_cross_entropy_with_logits(logits, torch.nan_to_num(y), reduction="none") * mask
    ).sum() / mask.sum().clamp(min=1)
    u = q.new_tensor([0.1, 0.5, 0.9])
    diff = torch.nan_to_num(q).unsqueeze(-1) - pred
    ok = torch.isfinite(q)
    quant = (torch.maximum(diff * u, diff * (u - 1)) * ok.unsqueeze(-1)).sum() / (
        3 * ok.sum().clamp(min=1)
    )
    return bce, quant


def restore(weights, partial, device, dtype):
    model = TemporalBranches(partial)
    model.load_state_dict(weights)
    return model.to(device=device, dtype=dtype).eval()


def tensors(d, device, partial):
    x = d["x"] if partial else d["x"][..., : len(CLOSED)]
    rows, _ = causal_windows(x, d["t"])
    return [torch.as_tensor(a, dtype=torch.float32, device=device) for a in (rows, *targets(d))]


def train(d, partial, seed, device, out, state, token):
    """Chaque permutation est déterministe par époque. L'état inclut optimiseur et générateurs."""
    start = time.perf_counter()
    torch.manual_seed(seed)
    if device != "cpu":
        torch.cuda.manual_seed(seed)
        torch.cuda.reset_peak_memory_stats()
    x, y, q = tensors(d, device, partial)
    m = TemporalBranches(partial).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=0.002)
    history = []
    best = float("inf")
    weights = None
    prev_seconds = 0
    if state.exists():
        old = torch.load(state, map_location="cpu", weights_only=True)
        if old["token"] == token:
            history = old["history"]
            best = old["best"]
            weights = old["weights"]
            m.load_state_dict(old["model"])
            opt.load_state_dict(old["optim"])
            torch.set_rng_state(old["rng"])
            if device != "cpu":
                torch.cuda.set_rng_state(old["gpu"])
            prev_seconds = old["seconds"]
    valid = torch.as_tensor(d["valid"], device=device)
    for epoch in range(len(history), EPOCHS):
        tr = torch.as_tensor(np.random.default_rng([seed, epoch]).permutation(d["train"]), device=device)
        stats = []
        m.train()
        for b in tr.split(BATCH):
            opt.zero_grad(set_to_none=True)
            logit, quant, _ = m(x[b])
            a, h = loss(logit, quant, y[b], q[b])
            (a + h).backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            stats.append(torch.stack([a.detach(), h.detach()]))
        m.eval()
        with torch.no_grad():
            logit, quant, _ = m(x[valid])
            a, h = loss(logit, quant, y[valid], q[valid])
            valid_bce = float(a.item())
            if not np.isfinite(valid_bce) or not torch.isfinite(y[valid]).any():
                raise ValueError("Aucune validation")
            if valid_bce < best:
                best = valid_bce
                weights = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
            train_a, train_h = torch.stack(stats).mean(0).tolist()
            history.append(
                {
                    "epoch": epoch + 1,
                    "bce": train_a,
                    "pinball": train_h,
                    "valid_bce": valid_bce,
                    "valid_pinball": h.item(),
                }
            )
        checkpoint = {
            "token": token,
            "history": history,
            "best": best,
            "weights": weights,
            "model": m.state_dict(),
            "optim": opt.state_dict(),
            "rng": torch.get_rng_state(),
            "gpu": None if device == "cpu" else torch.cuda.get_rng_state(),
            "seconds": time.perf_counter() - start + prev_seconds,
        }
        atomic(state, lambda p, checkpoint=checkpoint: torch.save(checkpoint, p))
    path = out / "weights.pt"
    atomic(path, lambda p: torch.save(weights, p))
    fixed = restore(
        torch.load(path, map_location="cpu", weights_only=True), partial, device, torch.float32
    )
    m.load_state_dict(weights)
    with torch.no_grad():
        torch.testing.assert_close(fixed(x[valid[:32]])[0], m.eval()(x[valid[:32]])[0], rtol=0, atol=0)
    gpu = device != "cpu"
    seconds = prev_seconds + time.perf_counter() - start
    save(
        out / "training.json",
        {
            "partial": partial,
            "seed": seed,
            "history": history,
            "best": best,
            "epoch": int(np.argmin([a["valid_bce"] for a in history])) + 1,
            "seconds": seconds,
            "rows_per_second": len(d["train"]) * EPOCHS / seconds,
            "device": device,
            "card": torch.cuda.get_device_name() if gpu else "cpu",
            "memory": torch.cuda.max_memory_allocated() if gpu else None,
            "checkpoint": sha(path),
            "token": token,
            "source": sha(Path(__file__)),
            "torch": str(torch.__version__),
            "batch": BATCH,
            "training_count": len(d["train"]),
            "parameters": sum(v.numel() for v in weights.values()),
        },
    )


@torch.inference_mode()
def predict(model, x, omit=-1):
    raw, quant, att = [], [], []
    for b in x.split(BATCH):
        a, q, w = model(b, omit)
        raw.append(a)
        quant.append(q)
        att.append(w)
    logits = torch.cat(raw).double()
    q = torch.cat(quant).double()
    q[:, :, 0] *= 16000
    q[:, :, 1] *= 8000
    result = (
        logits.sigmoid().cpu().numpy(),
        q.flatten(-2).cpu().numpy(),
        torch.cat(att).double().cpu().numpy(),
    )
    if any(not np.isfinite(v).all() for v in result):
        raise ValueError("Sortie de modèle non finie")
    return result


def benchmark(net, x, device, bf16=False):
    gpu = device != "cpu"

    def sync():
        if gpu:
            torch.cuda.synchronize()

    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
        predict(net, x[:32])
        sync()
        if gpu:
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        values = predict(net, x)
        sync()
        seconds = time.perf_counter() - start
    return values, {
        "rows": len(x),
        "seconds": seconds,
        "rows_per_second": len(x) / seconds,
        "memory": torch.cuda.max_memory_allocated() if gpu else None,
    }
