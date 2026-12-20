"""Centres et analogues immuables. Aucune issue de calibration ou de test dans la découverte."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans

from vol25.core import array, save, table
from vol25.data import ALL_SCALES

from .deep_data import windows
from .deep_net import SEEDS, UNITS, benchmark, load_encoder

K, NEIGHBOURS = 12, 7


def variants(method, seed):
    name = f"deep_{method}_{seed}"
    spec = [("", np.ones(UNITS, bool))]
    if method == "fusion" and seed == SEEDS[0]:
        for j, unit in enumerate(ALL_SCALES):
            only = np.arange(UNITS) == j
            spec += [("_only_" + unit, only), ("_drop_" + unit, ~only)]
    return [name + suffix for suffix, _ in spec], np.stack([g for _, g in spec])


def assignments(name, t, train, support, values, seed, template=None):
    """L'indisponibilité se distingue d'une famille calculée dont le support est faible."""
    fit = train & support
    z = values["cpu64"]
    ref = np.zeros(len(t), np.int64)
    chosen = np.full(len(t), -2, dtype=np.int16)
    distance = np.full(len(t), np.nan)
    stats = {"method": name, "support_train": fit.sum(), "support_total": support.sum()}
    centres = np.full((K, z.shape[1]), np.nan)
    if fit.sum() >= K:
        if template is None:
            centres = KMeans(n_clusters=K, n_init=5, random_state=seed).fit(z[fit]).cluster_centers_
        else:
            centres = template
        d = cdist(z[support], centres)
        chosen[support] = d.argmin(1)
        distance[support] = d.min(1)
        for j in range(K):
            q = np.flatnonzero(fit & (chosen == j))
            if not len(q):
                chosen[chosen == j] = -2
                continue
            ref[chosen == j] = t[q[distance[q].argmin()]]
        stats["support_by_family"] = np.bincount(chosen[fit], minlength=K).tolist()
        stats["fewer_than_30"] = sum(c < 30 for c in stats["support_by_family"])
        stats["minimum_margin"] = np.min(np.diff(np.sort(d, axis=1)[:, :2], axis=1))
        for label, v in values.items():
            if label == "cpu64":
                continue
            approx = cdist(v[support], centres).argmin(1)
            stats[label + "_changed"] = (approx != chosen[support]).sum()
            stats[label + "_max_error"] = np.abs(z[support] - v[support]).max()
    else:
        stats["warning"] = "Découverte insuffisante pour 12 centres"
    frame = pd.DataFrame({"t": t, "method": name, "family": chosen, "distance": distance, "ref_t": ref})
    return frame, stats, centres


def neighbours(data, method, z, target):
    """k=7 exact, même bibliothèque et même calendrier pour formes et représentations."""
    w = windows(data)
    with np.load(data / "train.npz") as a:
        train, y = a["labelled"], a["y"]
    ref = w["t"][train]
    if len(ref) < NEIGHBOURS:
        raise ValueError("Banque de sept analogues impossible")
    bank = z[train].reshape(len(ref), -1).astype(np.float64)
    query = np.flatnonzero((~w["train"]) & (w["t"] > ref.max()) & w["prefix"])
    # Restreindre aux deux partitions chronologiquement postérieures, jamais à la fin de découverte.
    from .paths import CAL

    query = query[w["t"][query] >= CAL]
    parts = []
    for a in range(0, len(query), 128):
        row = query[a : a + 128]
        distances = cdist(z[row].reshape(len(row), -1), bank)
        ids = distances.argsort(axis=1, kind="stable")[:, :NEIGHBOURS]
        scores = y[ids].mean(axis=1)
        parts.append(
            pd.DataFrame(
                {
                    "t": w["t"][row],
                    "method": method,
                    "up": scores[:, 0],
                    "down": scores[:, 1],
                    "radius": np.take_along_axis(distances, ids, 1)[:, -1],
                    **{f"ref{k + 1}": ref[ids[:, k]] for k in range(NEIGHBOURS)},
                }
            )
        )
    table(target, pd.concat(parts, ignore_index=True))


def project(method, seed, weights, device, data, dest, main=None):
    import torch

    w = windows(data)
    names, gates = variants(method, seed)
    model = load_encoder(method, weights, device)
    # Une colonne qui n'a jamais été vue ne doit pas agir via un poids aléatoire.
    with np.load(data / "train.npz") as pack:
        if method in ("ae", "ts2vec"):
            train = w["train"]
        elif method == "fusion":
            train = pack["labelled"]
        else:
            train = np.flatnonzero(pack["labelled"])[np.unique(pack["pairs"])]
    x, p = w["x"].copy(), w["partial"].copy()
    x[:, :, ~x[train, -1, :, -1].any(0)] = 0
    p[:, ~p[train, :, -1].any(0)] = 0
    active = x[:, -1, :, -1] > 0
    if method == "fusion":
        active |= p[:, :, -1] > 0
    result, bench = benchmark(model, x, p, gates, device)
    array(dest / "embedding.npy", result["cpu64"][0])
    # Une décision ne dépend pas d'une autre fenêtre, même au sein d'un lot d'inférence.
    q = int(np.flatnonzero(w["train"])[0])
    with torch.inference_mode():
        single = model.cpu().double()(
            torch.from_numpy(x[q : q + 1]).double(), torch.from_numpy(p[q : q + 1]).double()
        )
    np.testing.assert_allclose(single.numpy()[0], result["cpu64"][0, q], atol=1e-12, rtol=1e-12)
    frames, stats, centres = [], [], []
    frozen = None if main is None else np.load(main / "centres.npy")
    for j, (name, gate) in enumerate(zip(names, gates)):
        support = w["prefix"] & (active & gate).any(1)
        frame, proof, c = assignments(
            name,
            w["t"],
            w["train"],
            support,
            {k: v[j] for k, v in result.items()},
            seed,
            None if frozen is None else frozen[j],
        )
        frames.append(frame)
        stats.append(proof)
        centres.append(c)
    array(dest / "centres.npy", np.stack(centres))
    table(dest / "assign.parquet", pd.concat(frames, ignore_index=True))
    save(dest / "parity.json", {"benchmark": bench, "families": stats, "isolated_row_t": int(w["t"][q])})
    neighbours(data, names[0], result["cpu64"][0], dest / "knn.parquet")
