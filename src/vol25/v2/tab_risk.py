"""Risques de premier contact et recherche d'analogues V2 sans consultation du futur."""

from time import perf_counter

import numpy as np
import pandas as pd
from numba import njit
from scipy.spatial import cKDTree
from sklearn.metrics import average_precision_score

from V25_LAB_16000.vol25_v21.hazard import DiscreteHazard
from V25_LAB_16000.vol25_v21.metric import PairEncoder, StandardEncoder
from vol25.core import array, table

HORIZONS = (240, 720, 1440, 4320, 10080, 20160, 40320)


def cohort(lab, ix, days28=False):
    """Les journées UTC regroupent les observations sans succès dans la même journée."""
    key = "episode28" if days28 else "episode"
    ep = lab[key].to_numpy()[ix]
    return np.where(ep >= 0, ep, -1 - lab.decision_time.to_numpy()[ix] // 86400)


def weights(labels, groups):
    """Contribution égale des groupes dans chaque classe, conservation de la masse de la classe."""
    labels = np.asarray(labels)
    out = np.ones(len(labels))
    for value in np.unique(labels):
        mask = labels == value
        _, ids, count = np.unique(groups[mask], return_inverse=True, return_counts=True)
        out[mask] = mask.sum() / len(count) / count[ids]
    return out


def limited(ids, budget):
    if len(ids) <= budget:
        return ids
    return ids[np.linspace(0, len(ids) - 1, budget, dtype=int)]


@njit(cache=True)
def aj_neighbors(indices, durations, status, grid):
    """Aalen–Johansen exact sur une rangée de voisins, événements avant censure à égalité."""
    out = np.full((len(indices), len(grid), 3), np.nan, np.float32)
    for i in range(len(indices)):
        row = indices[i]
        order = row[np.argsort(durations[row])]
        n = len(row)
        j = 0
        surv = 1.0
        target = 0.0
        adverse = 0.0
        for b, right in enumerate(grid):
            while j < n and durations[order[j]] <= right:
                now = durations[order[j]]
                risk = n - j
                one = two = 0
                while j < n and durations[order[j]] == now:
                    s = status[order[j]]
                    one += int(s == 1)
                    two += int(s == 2 or s == 3)
                    j += 1
                target += surv * one / risk
                adverse += surv * two / risk
                surv *= 1 - (one + two) / risk
            if j < n or durations[order[n - 1]] >= right or surv == 0:
                out[i, b, 0] = target
                out[i, b, 1] = adverse
                out[i, b, 2] = surv
    return out


def check_mass(c):
    supported = np.isfinite(c).all(axis=-1)
    if not np.allclose(c[supported].sum(axis=-1), 1, atol=1.0e-6):
        raise AssertionError("Masse de risque")
    if np.any(np.diff(c[:, :, :2], axis=1) < -1.0e-6) or np.any(np.diff(c[:, :, 2], axis=1) > 1.0e-6):
        raise AssertionError("Incidence décroissante")


def sample_bank(groups):
    # Un seul instant par groupe, proche de son centre temporel.
    ordered = np.argsort(groups, kind="stable")
    _, starts, counts = np.unique(groups[ordered], return_index=True, return_counts=True)
    return np.sort(ordered[starts + counts // 2])


def neighbor(x, infer, lab, ix, feature_ix, name, seed, epochs, folder, models):
    status = lab.status.to_numpy()[ix]
    ok = np.isin(status, [0, 1, 2])
    groups = cohort(lab, ix, True)
    train = x[np.ix_(ix, feature_ix)].astype(float)
    encoder = StandardEncoder() if name == "knn" else PairEncoder(epochs=epochs, seed=seed)
    if (
        name == "kit_pair"
        and min(np.unique(groups[ok & ((status == 1) == v)]).size for v in (False, True)) < 2
    ):
        return None, {"status": "moins de deux groupes distincts par classe"}
    encoder.fit(train[ok], (status[ok] == 1).astype(int), groups[ok])
    selected = sample_bank(groups)
    bank = ix[selected]
    emb = encoder.transform(train[selected])
    k = min(12, len(bank))
    if k < 2:
        return None, {"status": "moins de deux références"}
    models[name] = (encoder, feature_ix, bank, emb)
    tree = cKDTree(emb)
    distances = np.empty((len(infer), k), np.float32)
    ids = np.empty((len(infer), k), np.int32)
    audit = {}
    for j in range(0, len(infer), 16384):
        sl = slice(j, j + 16384)
        points = encoder.transform(x[np.ix_(infer[sl], feature_ix)])
        if j == 0:
            sample = points[: min(256, len(points))]
            tic = perf_counter()
            ref = np.linalg.norm(emb[None] - sample[:, None], axis=2)
            exact = np.argsort(ref, axis=1, kind="stable")[:, :k]
            t0 = perf_counter() - tic
            tic = perf_counter()
            _, fast = tree.query(sample, k=k, workers=1)
            t1 = perf_counter() - tic
            score = aj_neighbors(
                exact, lab.duration28.to_numpy()[bank], lab.status28.to_numpy()[bank], np.array(HORIZONS)
            )
            actual = aj_neighbors(
                fast, lab.duration28.to_numpy()[bank], lab.status28.to_numpy()[bank], np.array(HORIZONS)
            )
            audit = {
                "queries": len(exact),
                "exact_seconds": t0,
                "index_seconds": t1,
                "recall": np.mean(
                    [len(np.intersect1d(a, b)) / k for a, b in zip(exact, fast, strict=True)]
                ),
                "different_scores": int(
                    (~np.isclose(score[:, 5, 0], actual[:, 5, 0], equal_nan=True)).sum()
                ),
                "different_flags_at_half": int(
                    ((score[:, 5, 0] > 0.5) != (actual[:, 5, 0] > 0.5)).sum()
                ),
            }
        distances[sl], ids[sl] = tree.query(points, k=k, workers=1)
    estimates = aj_neighbors(
        ids, lab.duration28.to_numpy()[bank], lab.status28.to_numpy()[bank], np.array(HORIZONS)
    )
    check_mass(estimates)
    array(folder / f"{name}_indices.npy", bank[ids].astype(np.int32))
    array(folder / f"{name}_distances.npy", distances)
    array(folder / f"{name}_bank.npy", bank)
    audit.update(n_bank=len(bank), k=k, missing_at_14d=int(np.isnan(estimates[:, 5, 0]).sum()))
    return estimates, audit


def competing(x, infer, lab, ix, feature_ix, folder, models):
    model = DiscreteHazard(HORIZONS, iterations=45)
    model.fit(
        x[np.ix_(ix, feature_ix)],
        lab.duration28.to_numpy()[ix],
        lab.status28.to_numpy()[ix],
        cohort(lab, ix, True),
    )
    models["hazard"] = (model, feature_ix)
    c = np.empty((len(infer), len(HORIZONS), 3), dtype=np.float32)
    for j in range(0, len(infer), 32768):
        sl = slice(j, j + 32768)
        raw = model.predict(x[np.ix_(infer[sl], feature_ix)])
        c[sl] = np.stack([raw.target_lower, raw.adverse_upper, raw.survival], axis=2)
    check_mass(c)
    return c, model.n_risk_


def records(prob, y):
    ok = np.isfinite(prob)
    n = ok.sum()
    if not n:
        return {"n": 0}, []
    y = y[ok].astype(float)
    prob = prob[ok]
    calibration = []
    bins = np.minimum((prob * 10).astype(int), 9)
    for i in np.unique(bins):
        rows = bins == i
        calibration.append(
            {
                "bin": i,
                "n": int(rows.sum()),
                "forecast": np.mean(prob[rows]),
                "observed": np.mean(y[rows]),
            }
        )
    return {
        "n": int(n),
        "forecast": float(prob.mean()),
        "observed": float(y.mean()),
        "brier": float(np.mean((prob - y) ** 2)),
        "ap": average_precision_score(y, prob) if 0 < y.sum() < n else None,
    }, calibration


def evaluate_risks(lab, test, pos, curves, folder, stop):
    """Uniquement après gel des scores. Résolutions coupées à la frontière du pli."""
    d = lab.duration28.to_numpy()[test]
    s = lab.status28.to_numpy()[test]
    fill = lab.fill_time.to_numpy()[test]
    bars = np.maximum(0, (stop - fill) // 60)
    rows = []
    reliability = []
    for b, h in enumerate(HORIZONS):
        valid = (
            (fill > 0)
            & (d > 0)
            & (bars >= np.minimum(d, h))
            & ((d >= h) | np.isin(s, [1, 2]))
            & ~((s == 3) & (d <= h))
        )
        group = cohort(lab, test, True)
        for k, cause in enumerate(["target", "adverse", "survival"]):
            y = (d <= h) & (s == k + 1) if k < 2 else (d > h) | ((d == h) & (s <= 0))
            models = [(name, c[pos, b, k]) for name, c in curves.items()]
            common = valid.copy()
            for _, p in models:
                common &= np.isfinite(p)
            for name, p in models:
                stats, cal = records(p[valid], y[valid])
                comp, _ = records(p[common], y[common])
                info = {"method": name, "minutes": h, "cause": cause}
                rows.append(
                    {
                        **info,
                        **stats,
                        "resolved": valid.sum(),
                        "n_test": len(test),
                        "common_n": comp["n"],
                        "common_brier": comp.get("brier"),
                        "groups": np.unique(group[valid]).size,
                    }
                )
                reliability.extend({**info, **row} for row in cal)
    table(folder / "horizons.parquet", pd.DataFrame(rows))
    table(folder / "calibration.parquet", pd.DataFrame(reliability))
