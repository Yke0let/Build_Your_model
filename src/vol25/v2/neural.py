"""Apprentissage V2 depuis les bougies natives, résultats de test exclus des travailleurs."""

from __future__ import annotations

import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from torch import nn
from torch.nn import functional as F

from vol25 import hpc
from vol25.core import RESERVED, array, atomic, save, sha
from vol25.discovery_models import Representation, metric_loss
from vol25.models import Model

from . import native
from .passage import plan

SCALES = ("M1", "M5", "M15", "H1", "H4")
REPS = ("siamese", "triplet", "supcon", "ts2vec")
METHODS = ("patchtst", "cross", "mamba", "lstm", "tcn", *REPS)


def _archive(path, values):
    def write(file):
        with file.open("wb") as stream:
            np.savez(stream, **values)

    atomic(path, write)


def updates(t):
    """Calcul au changement de quart d'heure, au démarrage et après toute lacune."""
    if not len(t) or np.any(np.diff(t) <= 0) or t[-1] >= RESERVED:
        raise ValueError("Calendrier neuronal invalide")
    fresh = (t % 900 == 0) | np.r_[True, np.diff(t) != 60]
    return np.flatnonzero(fresh), np.cumsum(fresh) - 1


def compress(data):
    """32 résumés de périodes consécutives par branche, avec indicateur de couverture."""
    result = []
    for name in SCALES:
        a = data[name]
        x = a.reshape(len(a), 32, -1, 7)
        complete = x[:, :, :, 5].min(2) > 0
        summary = np.stack(
            (
                x[:, :, 0, 0],
                x[:, :, :, 1].max(2),
                x[:, :, :, 2].min(2),
                x[:, :, -1, 3],
                x[:, :, :, 4].sum(2) / np.sqrt(float(x.shape[2])),
                complete,
                x[:, :, -1, 6],
            ),
            axis=-1,
        )
        summary[~complete] = 0
        result.append(summary.astype(np.float32))
    return np.stack(result, axis=2)


def groups_and_weights(y, ep, t):
    """Une masse égale par épisode de même classe, fréquence brute des classes conservée."""
    if y.shape != ep.shape or np.any((ep < 0) & (y == 1)):
        raise ValueError("Épisodes de succès absents")
    groups = np.where(y == 1, ep, -1 - t[:, None] // (14 * 86400))
    weights = np.zeros_like(y, dtype=np.float32)
    for s in (0, 1):
        for val in (0, 1):
            mask = y[:, s] == val
            if mask.any():
                unique, inv, n = np.unique(groups[mask, s], return_inverse=True, return_counts=True)
                weights[mask, s] = mask.sum() / len(unique) / n[inv]
    return groups, weights


def _sample(x, n):
    if len(x) == 0:
        raise ValueError("Échantillon vide")
    return x[np.linspace(0, len(x) - 1, min(n, len(x)), dtype=int)]


def prepare_fold(args):
    root, year, budget = args
    dest = root / "neural" / "inputs" / str(year)
    dest.mkdir(parents=True, exist_ok=True)
    t = np.load(root / "native" / "times.npy", mmap_mode="r")
    with np.load(root / "splits" / f"{year}.npz") as sp:
        train, valid, infer = [sp[k] for k in ("train", "valid", "infer")]
    if not (t[train].max() < t[valid].min() <= t[valid].max() < t[infer].min()):
        raise ValueError("Pli non chronologique")
    fresh, broadcast = updates(t[infer])
    ix = np.r_[train, valid]
    # Projection puis réduction immédiate aux seules dates historiques.
    labels = []
    for side in ("down", "up"):
        f = pd.read_parquet(
            root / "labels" / f"{side}.parquet",
            columns=["decision_time", "label_end", "status", "episode"],
            filters=[("decision_time", "<", int(t[infer[0]]))],
        )
        f = f.iloc[ix]
        if not np.array_equal(f.decision_time, t[ix]):
            raise ValueError("Index d'étiquettes incohérent")
        labels.append(f)
    valid_for_both = np.column_stack([f.status.isin([0, 1, 2]) for f in labels]).all(1)
    y = np.column_stack([f.status.eq(1) for f in labels]).astype(np.float32)
    ep = np.column_stack([f.episode for f in labels])
    end = np.column_stack([f.label_end for f in labels]).max(1)
    train_at = _sample(np.flatnonzero(valid_for_both[: len(train)]), budget)
    valid_at = len(train) + _sample(np.flatnonzero(valid_for_both[len(train) :]), max(512, budget // 2))
    if end[train_at].max() >= t[valid[0]] or end[valid_at].max() >= t[infer[0]]:
        raise ValueError("Issue postérieure à la frontière du bloc")
    a, b = ix[train_at], ix[valid_at]
    query = infer[fresh]
    times = t[a]
    groups, weights = groups_and_weights(y[train_at], ep[train_at], times)
    packed = {
        "train_i": a,
        "time": times,
        "groups": groups,
        "weights": weights,
        "query_i": query,
        "y": y[train_at],
        "valid_y": y[valid_at],
        "broadcast": broadcast,
        "valid_i": b,
        "cut": t[infer[0]],
        "latest_train_end": end[train_at].max(),
    }
    _archive(dest / "pack.npz", packed)
    store = native.Store(root / "native", SCALES)
    positions = np.r_[a, b, query]

    def build(path):
        out = np.lib.format.open_memmap(
            path, mode="w+", dtype=np.float32, shape=(len(positions), 32, 5, 7)
        )
        for start in range(0, len(positions), 512):
            batch = compress(store.batch(positions[start : start + 512]))
            if not np.isfinite(batch).all():
                raise ValueError("Entrées neuronales non finies")
            out[start : start + len(batch)] = batch
        out.flush()

    atomic(dest / "x.npy", build)
    stats = {
        "training": len(a),
        "validation": len(b),
        "inference": len(infer),
        "updates": len(query),
        "episodes": [len(np.unique(groups[y[train_at, s] == 1, s])) for s in (0, 1)],
        "digest": hpc.cache_key(
            sha(dest / "pack.npz"), sha(dest / "x.npy"), sha(native.__file__), sha(__file__)
        ),
    }
    save(dest / "summary.json", stats)
    return stats


class Cross(nn.Module):
    """Un Transformer temporel par branche, puis attention croisée depuis M1."""

    def __init__(self, dim=24):
        super().__init__()
        self.input = nn.Linear(7, dim)
        self.pos = nn.Parameter(torch.randn(1, 32, dim) * 0.02)
        self.scale = nn.Parameter(torch.randn(5, dim) * 0.02)
        self.layers = nn.ModuleList(
            [nn.TransformerEncoderLayer(dim, 4, 2 * dim, dropout=0.05, batch_first=True) for _ in SCALES]
        )
        self.attn = nn.MultiheadAttention(dim, 4, batch_first=True)
        self.output = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 2))

    def forward(self, x):
        z = []
        for j, layer in enumerate(self.layers):
            mask = x[:, :, j, 5] < 0.5
            valid = ~mask.all(1)
            hidden = layer(self.input(x[:, :, j]) + self.pos, src_key_padding_mask=mask & valid[:, None])
            z.append(hidden[:, -1] + self.scale[j])
        unavailable = x[:, -1, :, 5] < 0.5
        tokens = torch.stack(z, 1).masked_fill(unavailable[:, :, None], 0)
        unavailable = unavailable & ~unavailable.all(1, keepdim=True)
        pooled = self.attn(
            tokens[:, :1], tokens, tokens, key_padding_mask=unavailable, need_weights=False
        )[0]
        return self.output(pooled[:, 0] + tokens[:, 0])


class Learned(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.encoder = Representation("siamese" if name == "supcon" else name)
        self.head = nn.Sequential(nn.LayerNorm(24), nn.Linear(24, 2))

    def forward(self, x):
        return self.head(self.encoder.encode(x))


def build_model(name):
    if name in REPS:
        return Learned(name)
    if name == "cross":
        return Cross()
    model = Model(name)
    model.output[-1] = nn.Linear(32, 2)
    return model


def supervised_contrastive(z, labels, groups):
    """SupCon avec les groupes de l'ancre écartés du dénominateur comme du numérateur."""
    available = groups[:, None] != groups[None, :]
    positive = available & (labels[:, None] == labels[None, :])
    z = F.normalize(z, dim=-1)
    logits = (z @ z.T / 0.15).masked_fill(~available, -1e5)
    logp = F.log_softmax(logits, 1)
    n = positive.sum(1)
    return -(logp * positive).sum(1).div(n.clamp_min(1)).sum() / (n > 0).sum().clamp_min(1)


def loss(model, name, x, y, w, g, t):
    if name not in REPS:
        return (F.binary_cross_entropy_with_logits(model(x), y, reduction="none") * w).mean()
    if name == "ts2vec":
        aux = model.encoder.objective(x, None, None, None)
        rep = model.encoder.encode(x).detach()
    else:
        rep = model.encoder.encode(x)
        losses = []
        for j in (0, 1):
            if name == "supcon":
                z = supervised_contrastive(rep, y[:, j], g[:, j])
            else:
                # Remapper aussi les groupes négatifs pour que le contrôle V1 les conserve.
                ids = torch.unique(g[:, j], return_inverse=True)[1]
                z = metric_loss(name, rep, y[:, j], t, ids)
            losses.append(z)
        aux = torch.stack(losses).mean()
    probe = F.binary_cross_entropy_with_logits(model.head(rep.detach()), y, reduction="none")
    return (probe * w).mean() + aux


def _forward(model, values, size, embed=False):
    fn = model.encoder.encode if embed else model
    return torch.cat([fn(a) for a in values.split(size)])


def _fit(model, name, x, y, w, g, t, vx, vy, job):
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    history = []
    best = float("inf")
    best_epoch = 0
    n = job["batch_size"]
    accumulation = job.get("accumulation", 1)
    for epoch in range(1, job["epochs"] + 1):
        model.train()
        batch_loss = []
        for group in torch.randperm(len(x), device=x.device).split(n * accumulation):
            opt.zero_grad(set_to_none=True)
            for idx in group.split(n):
                value = loss(model, name, x[idx], y[idx], w[idx], g[idx], t[idx])
                (value * len(idx) / len(group)).backward()
                batch_loss.append(value.detach() * len(idx))
            nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            opt.step()
        model.eval()
        with torch.no_grad():
            val = F.binary_cross_entropy_with_logits(_forward(model, vx, 256), vy).item()
        history.append(
            {"epoch": epoch, "train": float(torch.stack(batch_loss).sum() / len(x)), "valid_bce": val}
        )
        if val < best:
            best, best_epoch = val, epoch
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if epoch - best_epoch >= 2:
            break
    model.load_state_dict(state)
    return history, best_epoch, state


def _prob(model, x):
    return model(x).float().sigmoid()


def _signal(p, threshold):
    valid = p > threshold
    return np.where(
        valid.any(1), np.sign(np.where(valid[:, 1], p[:, 1], 0) - np.where(valid[:, 0], p[:, 0], 0)), 0
    )


@torch.no_grad()
def _precision(model, vx, query, device, proba):
    threshold = np.quantile(_forward(model, vx, 256).sigmoid().cpu().numpy(), 0.99, axis=0)
    # Voisinage des seuils choisi sans étiquette, pour le seul diagnostic numérique.
    near = np.argsort(np.abs(proba - threshold).min(1), kind="stable")[:512]
    check = query[near]
    reference = proba[near]
    info = {"n": len(check), "q99_valid": threshold.tolist(), "near": near.tolist()}

    def measure(tag, batch):
        times = []
        for _ in range(4):
            if batch.is_cuda:
                torch.cuda.synchronize()
            start = perf_counter()
            value = _prob(model, batch)
            if batch.is_cuda:
                torch.cuda.synchronize()
            times.append(perf_counter() - start)
        value = value.cpu().numpy()
        info[tag] = {
            "max_delta": np.abs(reference - value).max(),
            "different_alerts": int(np.sum(_signal(reference, threshold) != _signal(value, threshold))),
            "seconds": times[1:],
            "per_second": len(value) / np.median(times[1:]),
        }

    measure("fp32", check)
    if device != "cpu":
        if torch.cuda.is_bf16_supported():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                measure("bf16", check)
        model.cpu()
        measure("cpu", check.cpu())
        model.to(device)
    return info


def bank(z, queries, g, y, train_i, k=7):
    """Une observation représentative par épisode et par sens, dans l'apprentissage purgé."""
    ids = []
    distances = []
    scores = []
    verification = []
    for j in (0, 1):
        # Le représentant de chaque groupe est le plus proche de la moyenne de ses vecteurs.
        unique, mem = np.unique(g[:, j], return_inverse=True)
        ref = []
        for e in range(len(unique)):
            rows = np.flatnonzero(mem == e)
            vec = z[rows]
            ref.append(rows[np.argmin(((vec - vec.mean(0)) ** 2).sum(1))])
        ref = np.asarray(ref)
        count = min(k, len(ref))
        idx = cKDTree(z[ref])
        d, loc = idx.query(queries, k=list(range(1, count + 1)), workers=1)
        sample = queries[:128]
        start = perf_counter()
        exact = np.linalg.norm(sample[:, None] - z[ref][None, :], axis=-1)
        iid = np.argsort(exact, axis=1, kind="stable")[:, :count]
        brute = perf_counter() - start
        start = perf_counter()
        idx.query(sample, k=list(range(1, count + 1)), workers=1)
        accelerated = perf_counter() - start
        agree = (iid[:, :, None] == loc[: len(iid), None, :]).any(2).mean()
        vote = y[ref[iid], j].sum(1)
        fast = y[ref[loc[: len(iid)]], j].sum(1)
        np.testing.assert_allclose(np.sort(exact, axis=1)[:, :count], d[: len(sample)], atol=1e-7)
        verification.append(
            {
                "bank": len(ref),
                "recall": float(agree),
                "vote_changes": int((vote != fast).sum()),
                "tree_seconds": accelerated,
                "brute_seconds": brute,
                "k": count,
                "checked": len(sample),
                "distance_max_delta": np.abs(np.sort(exact, axis=1)[:, :count] - d[: len(sample)]).max(),
            }
        )
        take = ref[loc]
        ids.append(np.pad(train_i[take], ((0, 0), (0, k - count)), constant_values=-1))
        distances.append(np.pad(d, ((0, 0), (0, k - count)), constant_values=np.inf))
        scores.append((y[take, j].sum(1) + 1) / (count + 2))
    return np.column_stack(scores), np.stack(ids, 1), np.stack(distances, 1), verification


def represent(model, train, query, pack, out, folder, job):
    z = _forward(model, train, 512, True).cpu().numpy().astype(float)
    q = _forward(model, query, 512, True).cpu().numpy().astype(float)
    center = z.mean(0)
    scale = z.std(0).clip(min=1e-6)
    z = (z - center) / scale
    q = (q - center) / scale
    fit = KMeans(5, n_init=5, random_state=job["seed"]).fit(z)
    family = fit.predict(q)
    y = pack["y"]
    tr = pack["train_i"]
    infos = []
    for k, c in enumerate(fit.cluster_centers_):
        ix = np.flatnonzero(fit.labels_ == k)
        order = ix[np.argsort(np.linalg.norm(z[ix] - c, axis=1), kind="stable")]
        if not len(ix):
            continue
        infos.append(
            {
                "family": k,
                "prototype": tr[order[0]],
                "n": len(ix),
                "winners": [tr[order[y[order, s] == 1][:3]].tolist() for s in (0, 1)],
                "losses": [tr[order[y[order, s] == 0][:3]].tolist() for s in (0, 1)],
                "rates": y[ix].mean(0).tolist(),
            }
        )
    save(folder / "families.json", infos)
    votes, nearest, distance, quality = bank(z, q, pack["groups"], y, tr)
    _archive(
        folder / "neighbors.npz",
        {
            "query_i": pack["query_i"],
            "indices": nearest,
            "distances": distance.astype(np.float32),
            "family": family,
            "train_i": tr,
            "train_z": z,
            "centers": fit.cluster_centers_,
            "center": center,
            "scale": scale,
            "train_family": fit.labels_,
        },
    )
    location = out / (job["name"] + "_neighbors.npy")
    array(location, votes[pack["broadcast"]])
    return quality


def task(job, device):
    started = perf_counter()
    torch.set_num_threads(1)
    torch.backends.mha.set_fastpath_enabled(False)
    name = job["name"]
    seed = job["seed"]
    torch.manual_seed(seed)
    folder = Path(job["root"]) / "neural"
    data = folder / "inputs" / str(job["year"])
    out = folder / str(job["year"]) / str(seed)
    dst = out / name
    dst.mkdir(exist_ok=True, parents=True)
    with np.load(data / "pack.npz") as f:
        pack = {k: f[k] for k in f.files}
    if pack["latest_train_end"] >= pack["cut"] or pack["cut"] >= RESERVED:
        raise ValueError("Dépassement du bloc historique")
    t, y, g, w, vy = [
        torch.as_tensor(pack[k], device=device) for k in ("time", "y", "groups", "weights", "valid_y")
    ]
    X = torch.tensor(np.load(data / "x.npy", mmap_mode="r"), device=device)
    x, vx, query = X.split([len(y), len(vy), len(pack["query_i"])])
    model = build_model(name).to(device)
    if device != "cpu":
        torch.cuda.reset_peak_memory_stats()
    history, best, state = _fit(model, name, x, y, w, g, t, vx, vy, job)
    weights = dst / "weights.pt"
    atomic(weights, lambda p: torch.save({"state": state, "job": job, "cutoff": int(pack["cut"])}, p))
    loc = out / f"{name}.npy"
    with torch.no_grad():
        before = _prob(model, query[:32])
        model = build_model(name).to(device).eval()
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True)["state"])
        torch.testing.assert_close(before, _prob(model, query[:32]))
        proba = _forward(model, query, 512).sigmoid().cpu().numpy()
        if not np.isfinite(proba).all():
            raise ValueError("Prédiction non finie")
        array(loc, proba[pack["broadcast"]])
        quality = represent(model, x, query, pack, out, dst, job) if name in REPS else []
        precision = _precision(model, vx, query, device, proba)
    metrics = {
        "name": name,
        "year": job["year"],
        "seed": seed,
        "device": device,
        "card": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "history": history,
        "best": best,
        "seconds": perf_counter() - started,
        "peak_bytes": torch.cuda.max_memory_allocated() if device != "cpu" else 0,
        "precision": precision,
        "neighbors": quality,
        "digest": job["digest"],
    }
    save(dst / "metrics.json", metrics)
    files = [loc, *dst.glob("*")]
    if name in REPS:
        files.append(out / (name + "_neighbors.npy"))
    return {**metrics, "files": {str(k): sha(k) for k in files if k.is_file()}}


def run(root, profile):
    root = Path(root)
    cfg = plan()[profile]
    dest = root / "neural"
    inputs = hpc.parallel_map(
        prepare_fold, [(root, y, cfg["budget"]) for y in cfg["folds"]], workers=min(2, len(cfg["folds"]))
    )
    jobs = [
        {
            "root": str(root),
            "year": yr,
            "seed": seed,
            "profile": profile,
            "name": name,
            "epochs": cfg["epochs"],
            "batch_size": 128 if name == "ts2vec" else 256,
            "digest": data["digest"],
        }
        for name in METHODS
        for yr, data in zip(cfg["folds"], inputs, strict=True)
        for seed in cfg["seeds"]
    ]
    with patch.object(hpc, "ROOT", root.parent / "hpc"):
        records = hpc.dispatch(task, jobs, workers=4, run_dir=dest / "scheduler")
    for record in records:
        if not all(Path(p).is_file() and sha(p) == h for p, h in record["files"].items()):
            raise ValueError(f"Sorties du cache altérées {record['name']}")
    result = {"inputs": inputs, "jobs": records}
    save(dest / "summary.json", result)
    return result


def evaluate_families(root, profile, out):
    from .neural_families import evaluate

    return evaluate(Path(root), profile, Path(out))
