"""GAN conditionnel récurrent et son témoin sans augmentation."""

import copy

import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from torch import nn
from torch.nn import functional as F

from .core import array, save


class SequenceHead(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.encoder = nn.GRU(inputs, 32, batch_first=True)
        self.head = nn.Linear(32, outputs)

    def forward(self, x):
        _, h = self.encoder(x)
        return self.head(h[-1])


class GAN(nn.Module):
    """Observations M1 sous forme de suites de rendements normalisés."""

    def __init__(self):
        super().__init__()
        self.generator = nn.GRU(11, 32, batch_first=True)
        self.project = nn.Linear(32, 1)
        self.judge = SequenceHead(4, 1)
        self.augmented = SequenceHead(1, 3)
        self.real_only = copy.deepcopy(self.augmented)
        self.register_buffer("mu", torch.zeros(()))
        self.register_buffer("sigma", torch.ones(()))

    def normalize(self, x):
        return (x[:, :, 0, 4:5] - self.mu) / self.sigma

    @staticmethod
    def condition(y):
        return F.one_hot(y, 3).float()[:, None, :].expand(-1, 32, -1)

    def generate(self, y):
        noise = torch.randn(len(y), 32, 8, device=y.device)
        states, _ = self.generator(torch.cat([noise, self.condition(y)], -1))
        return self.project(states)

    def discriminate(self, r, y):
        return self.judge(torch.cat([r, self.condition(y)], -1))

    def forward(self, x):
        obs = self.normalize(x)
        return self.augmented(obs), self.real_only(obs)


def train_gan(model, x, y, epochs, batch_size, out):
    r = model.normalize(x)
    opt_g = torch.optim.Adam([*model.generator.parameters(), *model.project.parameters()], lr=0.001)
    opt_d = torch.optim.Adam(model.judge.parameters(), lr=0.001)
    opt_c = torch.optim.Adam([*model.augmented.parameters(), *model.real_only.parameters()], lr=0.002)
    hist = []
    for epoch in range(epochs):
        losses = []
        for ix in torch.randperm(len(x), device=x.device).split(batch_size):
            real, cls = r[ix], y[ix]
            fake = model.generate(cls)
            opt_d.zero_grad()
            d = (
                F.softplus(-model.discriminate(real, cls)).mean()
                + F.softplus(model.discriminate(fake.detach(), cls)).mean()
            )
            d.backward()
            opt_d.step()
            opt_g.zero_grad()
            # Pénalité de dispersion pour éviter l'effondrement des trajectoires.
            g = (
                F.softplus(-model.discriminate(fake, cls)).mean()
                + 0.15 * (fake.std() - real.std()).square()
            )
            g.backward()
            opt_g.step()
            losses.append(torch.stack([d.detach(), g.detach()]))
        hist.append(torch.stack(losses).mean(0).tolist())

    # Même initialisation, mêmes vrais exemples et même nombre de pas.
    for epoch in range(epochs):
        for ix in torch.randperm(len(x), device=x.device).split(batch_size):
            real, cls = r[ix], y[ix]
            with torch.no_grad():
                extra = model.generate(cls[: max(1, len(cls) // 4)])
            opt_c.zero_grad()
            p = model.augmented(torch.cat([real, extra]))
            loss = F.cross_entropy(p, torch.cat([cls, cls[: len(extra)]]))
            loss += F.cross_entropy(model.real_only(real), cls)
            loss.backward()
            opt_c.step()
    with torch.no_grad():
        labels = torch.arange(300, device=x.device) % 3
        generated = model.generate(labels).squeeze(-1)
        # Les scénarios de stress restent des artefacts indépendants de l'évaluation.
        returns = generated * model.sigma + model.mu
        array(out / "gan_scenarios.npy", returns.cpu().numpy())
        array(out / "gan_conditions.npy", labels.cpu().numpy())
        extremes = returns.cumsum(1).abs().amax(1)
        trace = generated.cpu().numpy()
        real = r.squeeze(-1).cpu().numpy()
        index = NearestNeighbors(n_neighbors=1, n_jobs=1, algorithm="brute").fit(real)
        distances = index.kneighbors(trace)[0][:, 0]
        train_nn = index.kneighbors(real[:300], n_neighbors=2)[0][:, 1]
        diagnostics = {
            "losses_d_g": hist,
            "nearest_distance_min": float(distances.min()),
            "exact_matches": int((distances <= 1e-5).sum()),
            "median_generated_to_train": float(np.median(distances)),
            "median_train_to_other_train": float(np.median(train_nn)),
            "real_std": float(r.std()),
            "fake_std": float(generated.std()),
            "stress_ids": extremes.topk(10).indices.tolist(),
            "stress_q99_abs_cumulative_atr": float(torch.quantile(extremes, 0.99)),
        }
        save(out / "gan_diagnostics.json", diagnostics)
    return hist
