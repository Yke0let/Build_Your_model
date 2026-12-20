"""Trajectoires conditionnelles au remplissage et grille factorielle de l'audit local."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from numba import njit

from vol25.core import RESERVED
from vol25.v2.barriers import contact, tree
from vol25.v2.portfolio_engine import FEE, HORIZON, STOP, net_cents

FIXED = 1440
REPS = 64
DRAWS = 20000
SEED = 22042
BASE = ("observed", "observed", "hold")
CELLS = tuple(itertools.product(("observed", "matched"), ("observed", "random"), ("hold", "fixed")))
COMPARISONS = {
    "timing": (("observed", "random", "hold"), ("matched", "random", "hold")),
    "direction": (BASE, ("observed", "random", "hold")),
    "exit": (BASE, ("observed", "observed", "fixed")),
}


def strata(t, p):
    """Classes disponibles à la clôture. Aucun seuil appris sur les années de test."""
    if len(t) < 3 or t[-1] + 60 >= RESERVED or np.any(np.diff(t) <= 0) or np.any(t % 60):
        raise ValueError("Grille temporelle non admissible")
    dt = pd.to_datetime(t + 60, unit="s", utc=True)
    # Comparer les sommes entières sans arrondir le ratio.
    q = np.r_[np.int64(0), np.cumsum(p[:, 1] - p[:, 2])]
    fresh = np.full(len(t), 3, dtype=np.int8)
    j = np.arange(1499, len(t))
    j = j[t[j] - t[j - 1499] == 1499 * 60]
    a = q[j + 1] - q[j - 59]
    b = q[j - 59] - q[j - 1499]
    fresh[j] = np.where(
        b <= 0, 3, (120 * a >= 4 * b).astype(np.int8) + (120 * a >= 6 * b).astype(np.int8)
    )
    return ((dt.month.to_numpy() * 6 + dt.hour.to_numpy() // 4) * 4 + fresh).astype(np.int32)


def blocks(key, indices):
    """Plan d'appariement. Les destinations comprennent les alertes originales."""
    x = np.argsort(key, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(key[x])) + 1, len(x)]
    parts = []
    for i, j in itertools.pairwise(starts):
        pool = x[i:j]
        src = np.flatnonzero(key[indices] == key[pool[0]])
        if len(src):
            parts.append((src, pool))
    return parts


def paired_dates(plan, n, rng):
    selected = np.empty(n, dtype=np.int64)
    for src, pool in plan:
        selected[src] = rng.choice(pool, len(src), replace=False)
    return selected


@njit(cache=True)
def trajectories(t, p):
    """Index décision → (dernière barre, gain brut en centièmes, heure de sortie).

    Sortie 0 = maintien V2. Sortie 1 = échéance sans stop. Axe sens 0 = vente, 1 = achat.
    Seule la comptabilité lit cet index. La construction des signaux n'y accède pas.
    """
    n = len(t)
    a = tree(p[:, 0], p[:, 1], p[:, 2], p[:, 3])
    out = np.full((n, 2, 2, 3), -1, dtype=np.int64)
    end = n
    for j in range(n - 1, 1, -1):
        if j < n - 1 and t[j + 1] != t[j] + 60:
            end = j + 1
        if t[j] - t[j - 2] != 120:
            continue
        entry = p[j, 0]
        for kind in (0, 1):
            h = HORIZON if kind == 0 else FIXED
            last = min(j + h, end)
            for k in (0, 1):
                side = 2 * k - 1
                if kind == 1:
                    b = last
                elif side == 1:
                    b = contact(a, j, last, 1, entry - STOP, entry)
                else:
                    b = contact(a, j, last, 0, entry + STOP - 1, entry)
                if b < last:
                    op = side * (p[b, 0] - entry)
                    if op <= -STOP:
                        gross, when = op, t[b]
                    else:
                        gross, when = -STOP, t[b] + 60
                elif last == end and end < n and last < j + h:
                    b = end
                    gross, when = side * (p[b, 0] - entry), t[b]
                else:
                    b = last - 1
                    gross, when = side * (p[b, 3] - entry), t[b] + 60
                out[j - 2, kind, k, 0] = b
                out[j - 2, kind, k, 1] = gross
                out[j - 2, kind, k, 2] = when
    return out


@njit(cache=True)
def execute(t, lookup, indices, side, kind, isolated):
    """Réutiliser exactement la règle de blocage du moteur V2. Conserver le motif de refus."""
    earliest = 0
    blocked = 0
    rejected = 0
    rows = np.empty((len(indices), 6), dtype=np.int64)
    n = 0
    for j in range(len(indices)):
        i = indices[j]
        if not isolated and i < earliest:
            blocked += 1
            continue
        d = int(side[j])
        b, gross, when = lookup[i, kind, (d + 1) // 2]
        if b < 0:
            rejected += 1
            continue
        rows[n, 0] = i
        rows[n, 1] = d
        rows[n, 2] = gross
        rows[n, 3] = when
        rows[n, 4] = (when - t[i + 2]) // 60
        rows[n, 5] = b
        n += 1
        earliest = b + 1
    return rows[:n], blocked, rejected


def account(rows, t, days, blocked, rejected):
    net = net_cents(rows[:, 2])
    mins = rows[:, 4].sum()
    n = len(rows)
    days_ix = (rows[:, 3] - 1) // 86400 - (t[0] + 60) // 86400
    if len(days_ix) and (days_ix.min() < 0 or days_ix.max() >= days):
        raise ValueError("Sortie hors calendrier")
    daily = np.bincount(days_ix, weights=net, minlength=days).astype(float) / 100
    total = net.sum()
    vals = {
        "alerts": n + blocked + rejected,
        "trades": n,
        "blocked": blocked,
        "rejected": rejected,
        "up_trades": (rows[:, 1] == 1).sum(),
        "minutes": mins,
        "exposure": mins / (days * 1440),
        "gross_day": rows[:, 2].sum() / 100 / days,
        "fee_day": FEE * n / 100 / days,
        "net_day": total / 100 / days,
        "without_best": (total - net.max(initial=0)) / 100 / days,
        "without_worst": (total - net.min(initial=0)) / 100 / days,
    }
    return vals, daily


def bootstrap(diff, block, seed, reps=DRAWS):
    """IC et test bilatéral sur sommes calendaires, blocs circulaires de même longueur."""
    diff = np.asarray(diff, dtype=float)
    if not np.isfinite(diff).all() or not len(diff) or min(reps, block) <= 0:
        raise ValueError("Contraste non admissible")
    effect = float(diff.mean())
    n = len(diff)
    if n < 2 * block or np.count_nonzero(diff) < 4 or np.max(diff) == np.min(diff):
        return {"effect": effect, "lo": np.nan, "hi": np.nan, "p": np.nan}
    m, remainder = divmod(n, block)
    roots = np.random.default_rng(seed).integers(0, n, size=(reps, m + int(remainder > 0)))
    c = np.r_[0.0, np.cumsum(np.r_[diff, diff[:block]])]
    sums = (c[roots[:, :m] + block] - c[roots[:, :m]]).sum(axis=1)
    if remainder:
        sums += c[roots[:, -1] + remainder] - c[roots[:, -1]]
    means = sums / n
    lo, hi = np.quantile(means, [0.025, 0.975])
    p = (1 + np.sum(np.abs(means - effect) >= abs(effect))) / (1 + reps)
    return {"effect": effect, "lo": lo, "hi": hi, "p": p}


def compare(grid, daily, base):
    records = []
    for mode in ("portfolio", "isolated"):
        for factor, (a, b) in COMPARISONS.items():
            ix, jx = (mode, *a), (mode, *b)
            diff = daily[ix] - daily[jx]
            left, right = grid[ix], grid[jx]
            for size in (28, 56):
                r = bootstrap(diff, size, [SEED, base["year"], size, base["seed"]])
                records.append(
                    {
                        **base,
                        "mode": mode,
                        "factor": factor,
                        "block": size,
                        "left": "/".join(a),
                        "right": "/".join(b),
                        "days": len(diff),
                        "nonzero_days": int(np.count_nonzero(diff)),
                        **r,
                        **{
                            "delta_" + name: left[name] - right[name]
                            for name in ("exposure", "trades", "minutes", "net_trade")
                        },
                    }
                )
    return records


def factors(t, p, sig, base, days, reps=REPS):
    """Grille des 8 cellules par mode, tirages appariés entre les sorties."""
    strata_key = strata(t, p)
    candidates = np.flatnonzero(sig)
    match = blocks(strata_key, candidates)
    rng = np.random.default_rng([SEED, base["year"], base["seed"], int(base["name"] == "consensus")])
    cache = trajectories(t, p)
    # À liquidation commune, le prix d'origine est commun aux deux sens.
    fixed = cache[:, 1, :, :]
    valid = fixed[:, 0, 0] >= 0
    if not np.array_equal(fixed[:, 0, 2], fixed[:, 1, 2]) or np.any(
        fixed[valid, 0, 1] + fixed[valid, 1, 1] != 0
    ):
        raise AssertionError("Asymétrie de prix à horizon fixe")
    summaries = {}
    daily = {}
    raw = []
    cases = []
    for i in range(reps):
        draw = paired_dates(match, len(candidates), rng)
        if not np.array_equal(strata_key[draw], strata_key[candidates]):
            raise AssertionError("Strate incorrecte")
        order = np.argsort(draw)
        dates = draw[order]
        if (np.diff(dates) <= 0).any():
            raise AssertionError("Tirage avec remise")
        signs = 2 * rng.integers(0, 2, size=len(candidates), dtype=np.int8) - 1
        for timing, direction, policy in CELLS:
            matched = timing == "matched"
            if direction == "observed" and (matched or i > 0):
                continue
            ix = dates if matched else candidates
            s = signs[order] if matched else (sig[ix] if direction == "observed" else signs)
            details = {"timing": timing, "direction": direction, "exit": policy}
            for mode in ("portfolio", "isolated"):
                key = (mode, timing, direction, policy)
                rows, blocked, rejected = execute(
                    t, cache, ix, s, int(policy == "fixed"), mode == "isolated"
                )
                metrics, values = account(rows, t, days, blocked, rejected)
                metrics.update(up_alerts=(s > 0).sum(), shared_alerts=np.count_nonzero(sig[ix]))
                summaries.setdefault(key, []).append(metrics)
                if key not in daily:
                    daily[key] = np.zeros(days)
                daily[key] += values
                raw.append({**base, **details, "mode": mode, "draw": i, **metrics})
                if mode == "portfolio":
                    case = pd.DataFrame(
                        rows.copy(),
                        columns=["decision", "side", "gross_cents", "exit_time", "minutes", "b"],
                    )
                    case["decision_time"] = t[case.decision] + 60
                    case["fill_time"] = t[case.decision + 2]
                    case["trade"] = np.arange(len(rows))
                    case["entry_cents"] = p[rows[:, 0] + 2, 0]
                    case["exit_cents"] = case.entry_cents + case.side * case.gross_cents
                    case["net"] = net_cents(rows[:, 2]) / 100
                    j = rows[:, 5]
                    horizon = FIXED if policy == "fixed" else HORIZON
                    gap = (t[j] != t[j - 1] + 60) & (rows[:, 3] == t[j])
                    stop = (policy == "hold") & (rows[:, 2] <= -STOP)
                    case["reason"] = np.select(
                        (gap, stop, rows[:, 4] == horizon),
                        ("gap", "stop", "horizon"),
                        default="boundary",
                    )
                    cases.append(case.assign(**base, **details, draw=i))
    grid = {}
    for mode in ("portfolio", "isolated"):
        for timing, direction, policy in CELLS:
            key = (mode, timing, direction, policy)
            item = {
                **base,
                "mode": mode,
                "timing": timing,
                "direction": direction,
                "exit": policy,
                "identified": key in summaries,
                "reps": len(summaries.get(key, [])),
                "reason": "" if key in summaries else "Aucun sens observé hors alerte",
            }
            if key in summaries:
                frame = pd.DataFrame(summaries[key])
                item.update(frame.mean().to_dict())
                item.update(
                    up_share=item["up_trades"] / item["trades"] if item["trades"] else np.nan,
                    net_trade=item["net_day"] * days / item["trades"] if item["trades"] else np.nan,
                    up_alert_share=item["up_alerts"] / item["alerts"] if item["alerts"] else np.nan,
                    mean_duration=item["minutes"] / item["trades"] if item["trades"] else np.nan,
                )
                for fee in (0, 50, 100, 200):
                    item[f"cost_{fee}_net_day"] = item["gross_day"] - item["trades"] * fee / days
                daily[key] /= len(frame)
            grid[key] = item
    perday = pd.DataFrame({"/".join(key): vec for key, vec in daily.items()})
    perday["day"] = (t[0] + 60) // 86400 * 86400 + np.arange(days) * 86400
    return (
        list(grid.values()),
        compare(grid, daily, base),
        raw,
        pd.concat(cases, ignore_index=True),
        perday.assign(**base),
    )
