"""Horloges et barrières reconstruites directement sur les M1 admissibles."""

import numpy as np
import pandas as pd
from numba import njit

from .paths import HORIZONS, LIMIT, A, read
from .review_ledger import eq, must


@njit(cache=True)
def scan(times, prices, ix, side):
    """Toutes les minutes jusqu'à 28 jours. Aucune interpolation entre deux contacts."""
    result = np.zeros((len(ix), 9), dtype=np.int64)
    for r in range(len(ix)):
        i = ix[r] + 2
        if i >= len(times) or times[i] - times[i - 2] != 120:
            continue
        px = prices[i, 0]
        result[r, 0] = times[i]
        for k in range(40320):
            j = i + k
            if j >= len(times) or times[j] != times[i] + 60 * k:
                break
            result[r, 1] = k + 1
            up = (prices[j, 1 if side == 1 else 2] - px) * side
            down = (px - prices[j, 2 if side == 1 else 1]) * side
            if k < 20160:
                if result[r, 3] == 0:
                    result[r, 7] = max(result[r, 7], up)
                if result[r, 2] == 0 and result[r, 3] == 0:
                    result[r, 5] = max(result[r, 5], up)
                    result[r, 6] = max(result[r, 6], down)
            if up > 1600000 and not result[r, 2]:
                result[r, 2] = k + 1
            if down >= 800000 and not result[r, 3]:
                result[r, 3] = k + 1
            if result[r, 2] == result[r, 3] == k + 1:
                v = (prices[j, 0] - px) * side
                result[r, 4] = 1 if v > 1600000 else 2 if v <= -800000 else 0
            result[r, 8] = times[j] + 60
    return result


def classify(r, h):
    n, good, bad, order = r[:, 1:5].T
    g = np.where(good > 0, good, 50000)
    b = np.where(bad > 0, bad, 50000)
    d = np.minimum(np.minimum(g, b), np.minimum(n, h))
    s = np.select(
        [(g == d) & (b == d), g == d, b == d, n >= h], [np.where(order, order, 3), 1, 2, 0], -1
    )
    return d, s


def validate_targets(b):
    ts = b.time.to_numpy("i8")
    values = np.ascontiguousarray(
        np.rint(b[["open", "high", "low", "close"]].to_numpy() * 100).astype("i8")
    )
    idx = np.flatnonzero((ts + 60) % 14400 == 0)
    outcomes = pd.read_parquet(A / "market/labels.parquet")
    summary = []
    for side in (-1, 1):
        archived = outcomes.loc[outcomes.side == side]
        eq(archived.t, ts[idx] + 60, "Décision H4")
        r = scan(ts, values, idx, side)
        must(np.max(r[:, 8]) < LIMIT, "Cible hors limite")
        eq(archived.fill_time, np.where(r[:, 1] > 0, r[:, 0], -1), "Remplissage")
        eq(
            archived[["observed", "first_target", "first_adverse", "priority"]].to_numpy(),
            r[:, 1:5],
            "Contacts exacts",
        )
        eq(
            archived[["mfe", "mae", "potential"]].to_numpy(),
            np.where(r[:, 1, None] > 0, r[:, 5:8] / 100, np.nan),
            "Excursions cibles",
        )
        for h in HORIZONS:
            duration, status = classify(r, h)
            eq(archived[f"duration_{h}"], duration, "Durée")
            eq(archived[f"status_{h}"], status, "Statut")
            summary.append(
                {
                    "side": side,
                    "horizon": h,
                    "total": len(idx),
                    "success": (status == 1).sum(),
                    "adverse": (status == 2).sum(),
                    "tie": (status == 3).sum(),
                    "expired": (status == 0).sum(),
                    "censored": (status == -1).sum(),
                    "last": int(r[:, 8].max()),
                }
            )
    return pd.DataFrame(summary)


def bounds(t, unit):
    if unit == "MN":
        current = t.astype("datetime64[s]").astype("datetime64[M]")
        return tuple(
            a.astype("datetime64[s]").astype("i8")
            for a in (current - np.timedelta64(1, "M"), current, current + np.timedelta64(1, "M"))
        )
    step = int(unit[1:]) * {"M": 60, "H": 3600, "D": 86400, "W": 604800}[unit[0]]
    offset = 259200 if unit == "W1" else 0
    start = (t - offset) // step * step + offset
    return start - step, start, start + step


@njit(cache=True)
def shape(ts, prices, start, end):
    result = np.zeros((len(start), 9))
    for j in range(len(start)):
        minutes = (end[j] - start[j]) // 60
        if not minutes:
            continue
        i = np.searchsorted(ts, start[j])
        k = i + minutes - 1
        if i >= len(ts) or k >= len(ts) or ts[i] != start[j] or ts[k] != end[j] - 60:
            continue
        op = prices[i, 0]
        c = prices[k, 3]
        high = low = op
        for r in range(i, k + 1):
            high = max(high, prices[r, 1])
            low = min(low, prices[r, 2])
        width = high - low if high > low else 1.0
        result[j, 0] = op
        result[j, 1] = high
        result[j, 2] = low
        result[j, 3] = c
        result[j, 4] = (c - op) / width
        result[j, 5] = (high - max(c, op)) / width
        result[j, 6] = (min(c, op) - low) / width
        result[j, 7] = np.log(c / op) * 1000
        result[j, 8] = 1
    return result


def check_time(t, known, strict=False):
    must(np.asarray(t) < LIMIT, "Réserve verrouillée")
    must(
        np.asarray(known) < np.asarray(t) if strict else np.asarray(known) <= np.asarray(t),
        "Information future",
    )


def validate_time(b):
    ts = b.time.to_numpy("i8")
    must(ts[-1] + 60 < LIMIT and np.all(np.diff(ts) >= 60) and not np.any(ts % 60), "Horloge M1")
    f = pd.read_parquet(A / "data/features.parquet")
    t = f.t.to_numpy()
    eq(np.flatnonzero((ts + 60) % 14400 == 0), f.i, "Exhaustivité H4")
    eq(ts[f.i] + 60, t, "Position M1")
    p = np.ascontiguousarray(b[["open", "high", "low", "close"]].to_numpy(float))
    summary = []
    for unit in [k[:-10] for k in f.columns if k.endswith("_available")]:
        previous, left, right = bounds(t, unit)
        full = shape(ts, p, previous, left)
        names = ["open", "high", "low", "close", "body", "upper", "lower"]
        eq(f[[unit + "_" + x for x in names]].to_numpy(), full[:, :7], unit)
        eq(f[unit + "_mask"], full[:, 8], unit + " masque")
        available = f[unit + "_available"].to_numpy()
        eq(available, left * full[:, 8], unit + " heure")
        check_time(t, available)
        prefix = shape(ts, p, left, t)
        if unit != "M1":
            names = ["body", "upper", "lower", "ret"]
            eq(f["partial_" + unit + "_mask"], prefix[:, 8], unit + " masque partiel")
            eq(
                f[["partial_" + unit + "_" + x for x in names]].to_numpy(),
                prefix[:, 4:8].astype("f4"),
                unit + " partiel",
            )
            eq(
                f["partial_" + unit + "_fraction"],
                prefix[:, 8] * (t - left) / (right - left),
                unit + " fraction",
            )
        summary.append(
            {
                "unit": unit,
                "closed": int(full[:, 8].sum()),
                "partial": int(prefix[:, 8].sum()),
                "rows": len(t),
            }
        )
    must(len(summary) == 21, "Unités incomplètes")
    av = read(A / "data/availability.json")
    must(av["missing"] == np.sum(np.diff(ts) // 60 - 1) and av["m1"] == len(ts), "Couverture M1")
    return pd.DataFrame(summary)


def test_prefix_guard(implementation, x, k):
    """Le producteur reçoit uniquement des copies, jamais le flux de référence."""
    output = implementation(x.copy(), k)
    altered = x.copy()
    altered[k:] = altered[k:][::-1] * -2
    eq(output, implementation(altered, k), "Information future modifiée")
    eq(output, implementation(x[:k].copy(), k), "Futur tronqué")


def leak_checks():
    x = np.arange(12.0)
    test_prefix_guard(lambda a, k: a[k - 1], x, 4)
    try:
        test_prefix_guard(lambda a, k: a[k], x, 4)
    except AssertionError:
        pass
    else:
        raise AssertionError("Échec du témoin volontairement non causal")
    marks = pd.read_csv(A / "data/marks.csv")
    test = pd.read_csv(A / "pilot/future.csv")
    must(
        len(test) == 9 * len(set(marks.pointed) | set(marks.closed))
        and test["truncate"].all()
        and test.mutate.all(),
        "Repères vidéo sans preuve de troncature",
    )
    return {"true_positive": 1, "true_negative": 1, "pilot_checks": len(test)}
