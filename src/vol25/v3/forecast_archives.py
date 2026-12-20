"""Réexécution des transformations V2 gelées et contrôle exhaustif des voisins."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist

from vol25.core import sha
from vol25.v2.scoring import MEMBERS, NEIGHBORS
from vol25.v2.tab_risk import check_mass

from .forecast_data import NAMES, R, load_labels, positions, read_arrays
from .forecast_math import SIDES, decide, observed_labels, transform

REPS = ("siamese", "triplet", "supcon", "ts2vec")


def get_json(p):
    return json.loads(p.read_text())


def sources(year, seed):
    suffix = Path(str(year)) / str(seed)
    cats = [R / c / suffix for c in ("tab", "neural", "witness")]
    root = R / "scores" / suffix
    return [
        R / f"splits/{year}.npz",
        R / "neural/inputs" / str(year),
        *[R / f"labels/{side}.parquet" for side in NAMES],
        *[
            root / name
            for name in ("signals.parquet", "decisions.parquet", "calibration.json", "thresholds.json")
        ],
        *[p for cat in cats for p in cat.glob("*.npy")],
        *[cats[1] / key / n for key in REPS for n in ("weights.pt", "neighbors.npz")],
        *[
            p
            for side in NAMES
            for p in (cats[0] / "extras" / side).glob("*")
            if p.is_file() and p.suffix in (".joblib", ".npy", ".parquet")
        ],
        R / ".checkpoints/tabular.json",
    ]


def frozen_probabilities(year, seed, d):
    suffix = Path(str(year)) / str(seed)
    root = R / "scores" / suffix
    indexes = read_arrays(R / f"splits/{year}.npz")
    i = d["i"][d["test"]]
    id_test = positions(indexes["test"], i)
    idx = positions(indexes["infer"], i)
    signals = pd.read_parquet(root / "signals.parquet", use_threads=False).iloc[id_test]
    decisions = pd.read_parquet(root / "decisions.parquet", use_threads=False).iloc[id_test]
    np.testing.assert_array_equal(decisions.i, i)
    np.testing.assert_array_equal(decisions.decision_time, d["t"][d["test"]])
    thresholds = get_json(root / "thresholds.json")
    pars = get_json(root / "calibration.json")
    raw, prob = {}, {}
    sums = np.zeros((len(i), 2))
    for cat in ("tab", "neural", "witness"):
        for p in sorted((R / cat / suffix).glob("*.npy")):
            key = p.stem
            a = np.load(p, mmap_mode="r")[idx].astype(float).clip(0, 1)
            if key in raw or key not in thresholds or not np.isfinite(a).all():
                raise ValueError("Score V2 non concordant")
            raw[key] = a
            if key in MEMBERS:
                sums += a
            if key == "frequency":
                prob[key] = a
                continue
            prob[key] = np.column_stack(
                [
                    transform(a[:, j], pars[key][s]) if "intercept" in pars[key][s] else a[:, j]
                    for j, s in enumerate(NAMES)
                ]
            )
    both = MEMBERS + NEIGHBORS
    raw["consensus"] = raw["common_threshold"] = raw["uncalibrated"] = prob["uncalibrated"] = sums / len(
        MEMBERS
    )
    raw["with_neighbors"] = sum(raw[k] for k in both) / len(both)
    prob["consensus"] = prob["common_threshold"] = sum(prob[k] for k in MEMBERS) / len(MEMBERS)
    prob["with_neighbors"] = sum(prob[k] for k in both) / len(both)
    np.testing.assert_allclose(prob["consensus"], decisions[["down", "up"]], rtol=0, atol=1e-14)
    if set(prob) != set(thresholds):
        raise ValueError("Registre V2 incomplet")
    methods = {}
    for k in signals.columns:
        vals = signals[k].to_numpy()
        if k in prob:
            np.testing.assert_array_equal(decide(prob[k], thresholds[k]), vals)
            methods[k] = (raw[k], prob[k], np.asarray(thresholds[k]), vals)
        elif k.startswith("rule_") or k == "abstain":
            blank = np.full_like(sums, np.nan)
            methods[k] = (blank, blank, np.full(2, np.nan), vals)
        else:
            raise ValueError(f"Source V2 inconnue {k}")
    return methods, idx, pars


def reference_neural(z, g):
    ref = []
    for e in np.unique(g):
        rows = np.flatnonzero(g == e)
        v = z[rows]
        ref.append(rows[np.argmin(((v - v.mean(0)) ** 2).sum(1))])
    return np.asarray(ref)


def verify_search(query, embedding, bank, ids, distance):
    k = ids.shape[1]
    actual = cdist(query, embedding)
    order = np.argsort(actual, axis=1, kind="stable")[:, :k]
    nearest = bank[order]
    exact = np.take_along_axis(actual, order, axis=1)
    overlap = (nearest[:, :, None] == ids[:, None, :]).any(2).sum(1)
    return (
        {
            "bank": len(bank),
            "queries": len(ids),
            "k": k,
            "recall": float(overlap.mean() / k),
            "set_changes": int((overlap < k).sum()),
            "rank_changes": int((ids != nearest).any(1).sum()),
            "max_distance_delta": float(np.abs(exact - distance).max()),
        },
        nearest,
        exact,
    )


def neighbor_frame(i, t, name, side, ids, dist, groups, lab, cutoff):
    if (
        ids.min() < 0
        or ids.max() >= i.min()
        or not np.isfinite(dist).all()
        or (np.diff(dist, axis=1) < 0).any()
    ):
        raise ValueError("Liste de voisins incorrecte")
    if (np.diff(np.sort(groups, axis=1), axis=1) == 0).any():
        raise ValueError("Groupe dupliqué")
    n, k = ids.shape
    # Une seule lecture des issues de référence, suivie du développement par rang.
    refs, pos = np.unique(ids.ravel(), return_inverse=True)
    src = lab.iloc[refs]
    labels = observed_labels(src, cutoff)
    known = np.maximum(labels["known_at"], labels["amp_known_at"])
    if (known >= cutoff).any() or (known <= src.decision_time.to_numpy()).any() or cutoff >= min(t):
        raise ValueError("Voisin non résolu dans train")
    return pd.DataFrame(
        {
            "i": np.repeat(i, k),
            "t": np.repeat(t, k),
            "side": side,
            "method": name,
            "rank": np.tile(np.arange(k) + 1, n),
            "ref_i": ids.ravel(),
            "ref_t": src.decision_time.to_numpy()[pos],
            "distance": dist.ravel(),
            "group": groups.ravel(),
            "known_at": known[pos],
            "status": labels["status"][pos],
            "potential": labels["potential"][pos],
            "mae": labels["mae"][pos],
        }
    )


@torch.inference_mode()
def verify_neural(year, seed, i, device):
    from vol25.v2.neural import build_model

    base = R / "neural"
    data = base / "inputs" / str(year)
    pack = read_arrays(data / "pack.npz")
    j = positions(pack["query_i"], i)
    offset = len(pack["train_i"]) + len(pack["valid_i"])
    x = torch.as_tensor(np.load(data / "x.npy", mmap_mode="r")[offset + j], device=device)
    for name in REPS:
        folder = base / str(year) / str(seed) / name
        params = torch.load(folder / "weights.pt", map_location="cpu", weights_only=True)
        net = build_model(name)
        net.load_state_dict(params["state"])
        net.to(device).eval()
        z = torch.cat([net.encoder.encode(a) for a in x.split(512)]).cpu().numpy().astype(float)
        store = read_arrays(folder / "neighbors.npz")
        np.testing.assert_array_equal(store["query_i"][j], i)
        np.testing.assert_array_equal(store["train_i"], pack["train_i"])
        q = (z - store["center"]) / store["scale"]
        for h, side in enumerate(SIDES):
            g = pack["groups"][:, h]
            indexes = reference_neural(store["train_z"], g)
            ids, dist = (store[k][j, h, :] for k in ("indices", "distances"))
            quality, exact, exact_dist = verify_search(
                q, store["train_z"][indexes], pack["train_i"][indexes], ids, dist
            )
            groups = g[positions(pack["train_i"], ids)]
            yield name + "_neighbors", side, ids, dist, groups, quality, exact, exact_dist


def verify_tab(folder, i, j, lab):
    path = folder / "models.joblib"
    # Limite la désérialisation aux sorties locales vérifiées du pli V2.
    if sha(path) != get_json(R / ".checkpoints/tabular.json")["outputs"][str(path)]:
        raise ValueError("Empreinte des objets V2")
    models = joblib.load(path)
    x = np.load(R / "native/descriptors.npy", mmap_mode="r")
    for name in ("knn", "kit_pair"):
        encoder, cols, bank, embedding = models[name]
        q = encoder.transform(x[np.ix_(i, cols)])
        ids, dist = (
            np.load(folder / f"{name}_{k}.npy", mmap_mode="r")[j] for k in ("indices", "distances")
        )
        np.testing.assert_array_equal(bank, np.load(folder / f"{name}_bank.npy"))
        quality, exact, exact_dist = verify_search(q, embedding, bank, ids, dist)
        ep = lab.episode28.to_numpy()[ids]
        groups = np.where(ep >= 0, ep, -1 - lab.decision_time.to_numpy()[ids] // 86400)
        yield name, ids, dist, groups, quality, exact, exact_dist


def archive(year, seed, d, device):
    methods, pos, cal = frozen_probabilities(year, seed, d)
    i, t = d["i"][d["test"]], d["t"][d["test"]]
    cutoff = int(d["t"][d["valid"][0]])
    risk, neighbors, checks, drift = {}, [], [], []
    quant = np.full((len(i), 2, 6), np.nan)
    neural = list(verify_neural(year, seed, i, device))
    for s, (side, key) in enumerate(zip(SIDES, NAMES, strict=True)):
        folder = R / "tab" / str(year) / str(seed) / "extras" / key
        lab = load_labels(key, cutoff)
        updates = pd.read_parquet(folder / "updates.parquet", use_threads=False)
        if (updates.max_label_end >= updates.cutoff).any():
            raise ValueError("Mise à jour non chronologique")
        q = pd.read_parquet(folder / "quantiles.parquet", use_threads=False).iloc[pos]
        np.testing.assert_array_equal(q.decision_time, t)
        quant[:, s, :3] = q[["potential_0.1", "potential_0.5", "potential_0.9"]]
        for name in ("knn", "kit_pair", "hazard"):
            a = np.load(folder / f"{name}_incidence.npy", mmap_mode="r")[pos]
            check_mass(a)
            risk.setdefault(name, np.empty((len(i), 2, len(a[0]), 3)))[:, s] = a
        per_side = [(name, *items) for name, direction, *items in neural if direction == side]
        for name, ids, dist, g, check, exact, exact_dist in per_side + list(
            verify_tab(folder, i, pos, lab)
        ):
            frame = neighbor_frame(i, t, name, side, ids, dist, g, lab, cutoff)
            neighbors.append(frame)
            if name.endswith("_neighbors"):
                y = (frame.status.to_numpy().reshape(ids.shape) == 1).sum(1)
                np.testing.assert_allclose(
                    (y + 1) / (ids.shape[1] + 2), methods[name][0][:, s], atol=1e-6
                )
            changed = np.where(ids != exact)
            r, c = changed
            drift.append(
                pd.DataFrame(
                    {
                        "t": t[r],
                        "side": side,
                        "method": name,
                        "rank": c + 1,
                        "v2": ids[changed],
                        "exact": exact[changed],
                        "d_v2": dist[changed],
                        "d_exact": exact_dist[changed],
                    }
                )
            )
            checks.append({"method": name, "side": side, **check})
    return (
        methods,
        risk,
        quant,
        pd.concat(neighbors, ignore_index=True),
        checks,
        pd.concat(drift, ignore_index=True),
        cal,
    )
