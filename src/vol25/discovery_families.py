"""Rattachement hors entraînement, prototypes et incertitude par famille."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from .core import save, table
from .discovery_models import SEPARATION_S


def spaced(times, episodes):
    keep = []
    seen = set()
    last = -np.inf
    for i, t in enumerate(times):
        if episodes[i] >= 0 and episodes[i] in seen:
            continue
        if t - last >= SEPARATION_S:
            seen.add(episodes[i])
            keep.append(i)
            last = t
    return np.array(keep, dtype=int)


def frequencies(y):
    return (np.bincount(y, minlength=3) + 1.0) / (len(y) + 3.0)


def _fit(name, x, k, seed):
    if name == "kmeans":
        model = KMeans(n_clusters=min(k, len(x)), n_init=5, random_state=seed)
    elif name == "gmm":
        model = GaussianMixture(
            n_components=min(k, len(x)),
            covariance_type="diag",
            n_init=2,
            random_state=seed,
            reg_covar=1e-4,
        )
    else:
        model = HDBSCAN(min_cluster_size=k, min_samples=min(4, len(x)), n_jobs=1, copy=True)
    return model, model.fit_predict(x)


@dataclass
class Partition:
    name: str
    k: int
    seed: int

    def fit(self, x):
        self.model, self.labels = _fit(self.name, x, self.k, self.seed)
        self.index = NearestNeighbors(n_neighbors=1, n_jobs=1).fit(x)
        self.cutoff = {}
        for label in set(self.labels) - {-1}:
            members = x[self.labels == label]
            center = members.mean(0)
            radius = np.quantile(np.linalg.norm(members - center, axis=1), 0.99)
            self.cutoff[label] = (center, max(radius, 1e-5))
        return self

    def assign(self, x):
        if self.name == "hdbscan":
            labels = self.labels[self.index.kneighbors(x, return_distance=False)[:, 0]]
        else:
            labels = self.model.predict(x)
        for label, (center, radius) in self.cutoff.items():
            ids = np.flatnonzero(labels == label)
            labels[ids[np.linalg.norm(x[ids] - center, axis=1) > radius]] = -1
        return labels


def fit_families(name, x, y, train, times, seed, out, episodes):
    """Les répétitions et les sous-périodes sont projetées sur les mêmes ancres."""
    ix = spaced(times[train], episodes)
    if len(ix) < 10:
        raise ValueError("Moins de dix fenêtres temporellement indépendantes pour les familles")
    train, y, x = train[ix], y[ix], x[ix]
    scale = StandardScaler().fit(x)
    x = scale.transform(x)
    meta = {"train_indices": train, "scale": scale, "prior": frequencies(y), "variants": {}}
    prototypes = {}
    for k in [3, 6] if name != "hdbscan" else [4, 8]:
        tag = f"{name}_{k}"
        partition = Partition(name, k, seed).fit(x)
        stab = {}
        for key, subset, s in (
            ("seed", x, seed + 1),
            ("first_half", x[: len(x) // 2], seed),
            ("second_half", x[len(x) // 2 :], seed),
        ):
            if len(subset) < k:
                stab[key] = None
                continue
            other = Partition(name, k, s).fit(subset)
            stab[key] = float(adjusted_rand_score(partition.assign(x), other.assign(x)))
        cards = {}
        rates = {}
        for label, (center, radius) in partition.cutoff.items():
            ids = np.flatnonzero(partition.labels == label)
            order = ids[np.argsort(np.linalg.norm(x[ids] - center, axis=1))]
            prior = frequencies(y[ids])
            rates[label] = prior
            opp = order[y[order] != prior.argmax()]
            cards[int(label)] = {
                "prototype": int(train[order[0]]),
                "nearest": train[order[:4]].tolist(),
                "counterexamples": train[opp[:4]].tolist(),
                "n": len(ids),
                "counts": np.bincount(y[ids], minlength=3).tolist(),
                "train_probs": prior.tolist(),
                "radius": float(radius),
            }
        prototypes[tag] = {
            "ari": stab,
            "unknown": int(np.sum(partition.labels < 0)),
            "families": cards,
            "prior": meta["prior"].tolist(),
        }
        meta["variants"][tag] = (partition, rates)
    save(out / "prototypes.json", prototypes)
    return meta


def predict_families(meta, x, indices, out):
    x = meta["scale"].transform(x)
    frames = []
    probs = []
    for tag, (partition, rates) in meta["variants"].items():
        ids = partition.assign(x)
        p = np.tile(meta["prior"], (len(ids), 1))
        for label, prior in rates.items():
            p[ids == label] = prior
        probs.append(p)
        frames.append(
            pd.DataFrame(
                {
                    "index": indices,
                    "family": ids,
                    "method": tag,
                    "down": p[:, 0],
                    "flat": p[:, 1],
                    "up": p[:, 2],
                }
            )
        )
    if out is not None:
        table(out / "families.parquet", pd.concat(frames, ignore_index=True))
    return np.mean(probs, axis=0)


def score_families(out, y, times, seed=42):
    """Exécuter après gel, avec -1 hors de la période évaluée. Bootstrap par jour."""
    rows = pd.read_parquet(out / "families.parquet")
    rng = np.random.default_rng(seed)
    result = []
    valid = y[rows["index"].to_numpy()] >= 0
    for (tag, fam), sub in rows.loc[valid].groupby(["method", "family"]):
        ix = sub["index"].to_numpy()
        days, block = np.unique(times[ix] // 86400, return_inverse=True)
        counts = np.zeros((len(days), 3), dtype=int)
        np.add.at(counts, (block, y[ix]), 1)
        p = counts.sum(0) / len(ix)
        ci = [[None] * 3] * 2
        if len(days) >= 2:
            draws = counts[rng.integers(len(days), size=(500, len(days)))].sum(1)
            ci = np.quantile(draws / draws.sum(1, keepdims=True), [0.025, 0.975], axis=0).tolist()
        result.append(
            {
                "method": tag,
                "family": int(fam),
                "n": len(ix),
                "n_days": len(days),
                "probabilities": p.tolist(),
                "lower": ci[0],
                "upper": ci[1],
            }
        )
    save(out / "family_scores.json", result)
    return result
