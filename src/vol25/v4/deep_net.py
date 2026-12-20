"""Représentations V4. Un exemple est un préfixe déjà purgé, jamais une trajectoire future."""

import copy
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from vol25.core import atomic, save, sha
from vol25.data import ALL_SCALES
from vol25.discovery_models import hierarchy

METHODS = ("ae", "ts2vec", "siamese", "triplet", "supcon", "fusion")
PAIRS = ("siamese", "triplet", "supcon")
SEEDS = (42, 137)
UNITS = len(ALL_SCALES)
DEPTH, D, BATCH, EPOCHS = 20, 32, 128, 12
LEARNING_RATE = 0.002


def deterministic(device):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if device.startswith("cuda"):
        torch.cuda.set_device(0)


class Encoder(nn.Module):
    """Projection séparée par unité puis somme, convolution causale aux rangs relatifs.

    La projection linéaire sans biais sur les 21 blocs est la somme exacte de
    21 applications linéaires distinctes. Retirer une branche annule son bloc.
    """

    def __init__(self, method):
        super().__init__()
        if method not in METHODS:
            raise ValueError(method)
        self.method = method
        self.start = nn.Linear(UNITS * 5, D, bias=False)
        self.convs = nn.ModuleList(nn.Conv1d(D, D, 3, dilation=d) for d in (1, 2, 4, 8))
        self.norms = nn.ModuleList(nn.LayerNorm(D) for _ in self.convs)
        if method == "ae":
            self.decoder = nn.Sequential(nn.Linear(D, 128), nn.SiLU(), nn.Linear(128, DEPTH * UNITS * 4))
        elif method == "siamese":
            self.similarity = nn.Sequential(nn.Linear(D, 32), nn.SiLU(), nn.Linear(32, 1))
        elif method == "fusion":
            self.forming = nn.Linear(UNITS * 6, D, bias=False)
            self.readout = nn.Sequential(nn.Linear(D * 3, D), nn.SiLU(), nn.LayerNorm(D))
            self.logits = nn.Linear(D, 2)

    def sequence(self, x, augment=False):
        h = self.start(x.flatten(2))
        if augment:
            h = h * (torch.rand((*h.shape[:2], 1), device=h.device) >= 0.35)
        for norm, layer in zip(self.norms, self.convs):
            # La sortie de rang j n'utilise jamais un rang > j.
            c = layer(F.pad(h.transpose(1, 2), (2 * layer.dilation[0], 0))).transpose(1, 2)
            h = norm(h + F.silu(c))
        return h

    def forward(self, x, partial):
        h = self.sequence(x)
        if self.method == "fusion":
            fp = self.forming(partial.flatten(1))
            z = self.readout(torch.cat((h[:, -1], h.mean(1), fp), 1))
        elif self.method == "ts2vec":
            z = h.amax(1)
        else:
            z = (h[:, -1] + h.mean(1)) * 0.5
        return F.normalize(z, dim=1)

    def objective(self, x, p, ix, y=None, pairs=None):
        if self.method == "ts2vec":
            # Découpes contiguës, croisées sur les rangs 4 à 15 des seules 20 bougies connues.
            left = self.sequence(x[ix, :-4], True)[:, 4:]
            right = self.sequence(x[ix, 4:], True)[:, :-4]
            return hierarchy(left, right)
        if self.method == "ae":
            z = self(x[ix], p[ix])
            pred = self.decoder(z).view(-1, DEPTH, UNITS, 4)
            mask = x[ix, ..., -1:]
            return ((pred - x[ix, ..., :4]).square() * mask).sum() / (4 * mask.sum()).clamp_min(1)
        if self.method == "fusion":
            z = self(x[ix], p[ix])
            return F.binary_cross_entropy_with_logits(self.logits(z), y[ix])
        use = pairs[ix].T.reshape(-1)
        a, pos, neg = self(x[use], p[use]).chunk(3)
        if self.method == "siamese":
            same = self.similarity((a - pos).abs())
            opposite = self.similarity((a - neg).abs())
            return (F.softplus(-same) + F.softplus(opposite)).mean() / 2
        if self.method == "triplet":
            return F.triplet_margin_loss(a, pos, neg, margin=0.3)
        # InfoNCE autour de chaque ancre. Les deux vues positives sont
        # issues d'une même classe à dates distinctes, avec un négatif miné.
        logits = torch.stack(((a * pos).sum(-1), (a * neg).sum(-1)), 1) / 0.15
        return -logits.log_softmax(1)[:, 0].mean()


def fit(method, seed, data, device, dest, checkpoint, token, epochs=EPOCHS):
    """Les données fournies ici ne contiennent que la partition de découverte."""
    gpu = device.startswith("cuda")
    torch.manual_seed(seed)
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    x, p = (torch.as_tensor(data[k], dtype=torch.float32, device=device) for k in ("x", "partial"))
    y = torch.as_tensor(data["y"], device=device, dtype=x.dtype) if method == "fusion" else None
    pairs = torch.as_tensor(data["pairs"], device=device, dtype=torch.long) if method in PAIRS else None
    n = len(pairs) if pairs is not None else len(x)
    if n < 2:
        raise ValueError(f"{method}, support de découverte insuffisant")
    model = Encoder(method).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    history, elapsed = [], 0
    if checkpoint.exists():
        old = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if old["token"] == token:
            model.load_state_dict(old["model"])
            optimizer.load_state_dict(old["optimizer"])
            torch.set_rng_state(old["cpu_rng"])
            if gpu:
                torch.cuda.set_rng_state(old["gpu_rng"])
            history, elapsed = old["history"], old["elapsed"]
    started = time.monotonic()
    for epoch in range(len(history), epochs):
        order = np.random.default_rng([seed, epoch]).permutation(n)
        total = torch.zeros((), device=device)
        for ix in torch.as_tensor(order, device=device).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            loss = model.objective(x, p, ix, y, pairs)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += loss.detach() * len(ix)
        history.append(float(total.item() / n))
        state = {
            "token": token,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "cpu_rng": torch.get_rng_state(),
            "gpu_rng": torch.cuda.get_rng_state() if gpu else None,
            "history": history,
            "elapsed": elapsed + time.monotonic() - started,
        }
        atomic(checkpoint, lambda f, state=state: torch.save(state, f))
    seconds = elapsed + time.monotonic() - started
    path = dest / "weights.pt"
    atomic(path, lambda f: torch.save(model.state_dict(), f))
    loaded = load_encoder(method, path, device)
    with torch.inference_mode():
        torch.testing.assert_close(model.eval()(x[:32], p[:32]), loaded(x[:32], p[:32]), rtol=0, atol=0)
    save(
        dest / "training.json",
        {
            "method": method,
            "seed": seed,
            "token": token,
            "epochs": epochs,
            "loss": history,
            "anchors": n,
            "device": device,
            "gpu": torch.cuda.get_device_name() if gpu else None,
            "torch": str(torch.__version__),
            "seconds": seconds,
            "anchors_per_second": epochs * n / seconds,
            "weights_sha256": sha(path),
            "peak_bytes": torch.cuda.max_memory_allocated() if gpu else None,
            "parameters": sum(a.numel() for a in model.parameters()),
        },
    )


def load_encoder(method, path, device):
    net = Encoder(method)
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return net.to(device).eval()


@torch.inference_mode()
def benchmark(net, x, partial, gates, device):
    """Même réseau figé dans les trois précisions. Le CPU64 commande l'affectation publiée."""
    base = copy.deepcopy(net).double().cpu()
    records, predictions = {}, {}
    cases = [("cpu64", base, "cpu", torch.float64)]
    if device.startswith("cuda"):
        cases.append(("fp32", net, device, torch.float32))
        if torch.cuda.is_bf16_supported():
            cases.append(("bf16", net, device, torch.float32))
    for label, model, target, dtype in cases:
        gpu = target.startswith("cuda")
        rows, fp, g = (torch.as_tensor(a, dtype=dtype, device=target) for a in (x, partial, gates))
        with torch.autocast("cuda", enabled=label == "bf16", dtype=torch.bfloat16):
            model(rows[:32], fp[:32])
            if gpu:
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            start = time.monotonic()
            outputs = []
            # Plusieurs ablations évaluées en une passe pour éviter le surcoût de l'ordonnanceur GPU.
            per = max(1, 1024 // len(g))
            for r, f in zip(rows.split(per), fp.split(per)):
                xx = (r[None] * g[:, None, None, :, None]).flatten(0, 1)
                pp = (f[None] * g[:, None, :, None]).flatten(0, 1)
                z = model(xx, pp)
                outputs.append(z.view(len(g), len(r), D))
            z = torch.cat(outputs, dim=1)
            if gpu:
                torch.cuda.synchronize()
            seconds = time.monotonic() - start
            records[label] = {
                "seconds": seconds,
                "windows": len(rows) * len(g),
                "per_second": len(rows) * len(g) / seconds,
                "gpu_bytes": torch.cuda.max_memory_allocated() if gpu else None,
            }
            predictions[label] = z.double().cpu().numpy()
            if not np.isfinite(predictions[label]).all():
                raise ArithmeticError(f"{label}, représentation non finie")
    return predictions, records
