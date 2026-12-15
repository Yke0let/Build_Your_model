"""Registre expérimental. L'ajustement ne reçoit jamais les cibles du bloc futur."""

from pathlib import Path
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.nn import functional as F

from .core import array, atomic, save, table
from .discovery_families import fit_families, predict_families, score_families, spaced
from .discovery_gan import GAN, train_gan
from .discovery_models import (
    CLUSTERS,
    LANGUAGE,
    REPRESENTATIONS,
    SEPARATION_S,
    Graph,
    Representation,
    Tokens,
)
from .discovery_vision import VISION, Vision, candles, localization_loss, localize

METHODS = [*REPRESENTATIONS, *VISION, *LANGUAGE, "gnn", "gan"]
__all__ = ["METHODS", "experiment", "predict", "score_families"]


def build(name):
    if name in VISION:
        return Vision(name)
    if name in LANGUAGE:
        return Tokens(name)
    if name in REPRESENTATIONS:
        return Representation(name)
    if name == "gnn":
        return Graph()
    if name == "gan":
        return GAN()
    raise KeyError(name)


def _learn(name, model, x, y, times, epochs, batch_size, out, episodes):
    model.train()
    if name in LANGUAGE:
        r = x[:, :, 0, 4]
        model.edges.copy_(torch.quantile(r, torch.arange(1, 32, device=x.device) / 32.0))
    elif name == "gan":
        model.mu.copy_(x[:, :, 0, 4].mean())
        model.sigma.copy_(x[:, :, 0, 4].std().clamp_min(1e-6))
        return train_gan(model, x, y, epochs, batch_size, out)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    losses = []
    if name == "ts2vec":
        batch_size = min(128, batch_size)
    for epoch in range(epochs):
        terms = []
        for ix in torch.randperm(len(x), device=x.device).split(batch_size):
            opt.zero_grad(set_to_none=True)
            if name in REPRESENTATIONS:
                loss = model.objective(x[ix], y[ix], times[ix], episodes[ix])
            else:
                logits, aux = model(x[ix])
                loss = F.cross_entropy(logits, y[ix])
                if name == "yolo":
                    loss += localization_loss(*aux)
                if name in LANGUAGE:
                    loss += 0.3 * aux
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            terms.append(loss.detach())
        losses.append(float(torch.stack(terms).mean()))
    return losses


@torch.no_grad()
def _vectors(model, x, batch_size):
    model.eval()
    z = []
    anomaly = []
    for data in x.split(batch_size):
        v = model.encode(data)
        z.append(v)
        if hasattr(model, "decode"):
            err = (model.decode(v) - data.flatten(1)).square().mean(1)
            anomaly.append(err)
    return torch.cat(z).cpu().numpy(), (torch.cat(anomaly).cpu().numpy() if anomaly else None)


def _fit_probe(name, model, x, train, y, times, batch_size, seed, out, episodes):
    z, err = _vectors(model, x, batch_size)
    bundle = {"threshold": float(np.quantile(err, 0.99)) if err is not None else None}
    if name in CLUSTERS:
        bundle["families"] = fit_families(name, z, y, train, times, seed, out, episodes)
    elif name == "knn":
        ix = spaced(times[train], episodes)
        scale = StandardScaler().fit(z[ix])
        index = NearestNeighbors(n_neighbors=min(len(ix), 11), n_jobs=1).fit(scale.transform(z[ix]))
        bundle.update(scale=scale, index=index, times=times[train][ix], ix=train[ix], labels=y[ix])
    else:
        bundle["probe"] = make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=500, random_state=seed)
        )
        bundle["probe"].fit(z, y)
    return bundle


def _probe(name, model, bundle, x, infer, times, batch_size, out):
    z, err = _vectors(model, x, batch_size)
    if err is not None and out is not None:
        table(
            out / "anomalies.parquet",
            pd.DataFrame({"index": infer, "mse": err, "atypical": err > bundle["threshold"]}),
        )
    if name in CLUSTERS:
        return predict_families(bundle["families"], z, infer, out)
    if name == "knn":
        dist, near = bundle["index"].kneighbors(bundle["scale"].transform(z))
        if np.any(times[infer, None] - bundle["times"][near] < SEPARATION_S):
            raise ValueError("Recouvrement avec un voisin")
        if out is not None:
            table(
                out / "neighbors.parquet",
                pd.DataFrame(
                    {
                        "index": infer,
                        "nearest": bundle["ix"][near[:, 0]],
                        "distance": dist[:, 0],
                        "neighbors": list(bundle["ix"][near]),
                        "labels": list(bundle["labels"][near]),
                    }
                ),
            )
        counts = np.eye(3)[bundle["labels"][near]].sum(1)
        return (counts + 1) / (counts.sum(1, keepdims=True) + 3)
    head = bundle["probe"]
    p = np.zeros((len(z), 3))
    p[:, head.classes_] = head.predict_proba(z)
    return p


@torch.no_grad()
def _infer(name, model, bundle, x, infer, times, batch_size, out):
    model.eval()
    if name in REPRESENTATIONS:
        return _probe(name, model, bundle, x, infer, times, batch_size, out)
    probabilities = []
    detail = []
    for data in x.split(batch_size):
        logits, aux = model(data)
        probabilities.append(logits.softmax(-1))
        if name == "yolo":
            detail.append(localize(*aux))
        elif name == "gan":
            detail.append(aux.softmax(-1))
    if out is not None:
        if name == "yolo":
            wanted, found, hit, iou = torch.stack(detail).sum(0).tolist()
            save(
                out / "localization.json",
                {
                    "annotations": int(wanted),
                    "detected": int(found),
                    "correct": int(hit),
                    "precision": hit / found if found else None,
                    "recall": hit / wanted if wanted else None,
                    "mean_cell_iou": iou / wanted if wanted else None,
                },
            )
        elif name == "gan":
            array(out / "gan_real_only.npy", torch.cat(detail).cpu().numpy())
        if name in VISION:
            gallery, _ = candles(x[:16, :, 0, :4], mask=x[:16, :, 0, 5] > 0.5)
            array(out / "candles.npy", gallery.cpu().numpy())
    return torch.cat(probabilities).cpu().numpy()


def _input(x, indices, device):
    return torch.as_tensor(np.ascontiguousarray(x[indices]), dtype=torch.float32, device=device)


def predict(out, x, infer, times, device="cpu", batch_size=128):
    """Charger uniquement des artefacts locaux de confiance (joblib)."""
    out = Path(out)
    checkpoint = torch.load(out / "weights.pt", map_location="cpu", weights_only=True)
    if times[infer].min() <= checkpoint["last_train"]:
        raise ValueError("L'inférence doit être postérieure à l'apprentissage")
    name = checkpoint["name"]
    model = build(name)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    bundle = joblib.load(out / "probe.joblib") if name in REPRESENTATIONS else None
    return _infer(name, model, bundle, _input(x, infer, device), infer, times, batch_size, None)


def experiment(name, x, y, train, infer, times, out, device, seed, epochs, batch_size, episode_ids=None):
    start = perf_counter()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if min(epochs, batch_size, len(infer)) < 1 or len(train) < 2:
        raise ValueError("Échantillon ou budget vide")
    if times[train].max() >= times[infer].min() or np.any(np.diff(times[train]) <= 0):
        raise ValueError("Pli non chronologique")
    if x.shape[1:] != (32, 5, 7) or not np.isin(y[train], [0, 1, 2]).all():
        raise ValueError("Contrat des séquences non respecté")
    torch.manual_seed(seed)
    model = build(name).to(device)
    data = _input(x, train, device)
    labels = torch.as_tensor(y[train], dtype=torch.long, device=device)
    clock = torch.as_tensor(times[train], dtype=torch.long, device=device)
    episodes = (
        np.asarray(episode_ids)[train]
        if episode_ids is not None
        else np.full(len(train), -1, dtype=np.int64)
    )
    groups = torch.as_tensor(episodes, dtype=torch.long, device=device)
    losses = _learn(name, model, data, labels, clock, epochs, batch_size, out, groups)
    bundle = None
    if name in REPRESENTATIONS:
        bundle = _fit_probe(name, model, data, train, y[train], times, batch_size, seed, out, episodes)
        atomic(out / "probe.joblib", lambda p: joblib.dump(bundle, p))
    checkpoint = {"name": name, "model": model.state_dict(), "last_train": int(times[train].max())}
    atomic(out / "weights.pt", lambda p: torch.save(checkpoint, p))
    prob = _infer(name, model, bundle, _input(x, infer, device), infer, times, batch_size, out)
    sample = infer[:batch_size]
    recovered = predict(out, x, sample, times, device, batch_size)
    delta = float(np.abs(prob[: len(sample)] - recovered).max())
    np.testing.assert_allclose(prob[: len(sample)], recovered, rtol=2e-5, atol=2e-6)
    if not np.isfinite(prob).all():
        raise ValueError("Probabilités non finies")
    params = sum(v.numel() for v in model.parameters())
    save(
        out / "discovery.json",
        {
            "name": name,
            "parameters": params,
            "episode_ids": episode_ids is not None,
            "device": str(device),
            "seed": seed,
            "epochs": epochs,
            "batch_size": batch_size,
            "losses": losses,
            "train": len(train),
            "inference": len(infer),
            "reload_max_abs": delta,
            "seconds": perf_counter() - start,
        },
    )
    return prob
