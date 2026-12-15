"""Contrôle conditionnel de calendrier à durée et fréquence identiques."""

import numpy as np

from .sim import diagnostics, simulate
from .validation import bootstrap, check_time


def matched(df, trades, scale, seed=42, reps=32, cost=0.1):
    """Randomise each fill inside a disjoint interval, preserving side, bars and size.

    These are conditional random schedules, not deployable policies. Exit at close
    after the matched number of minutes. The observed schedule is a valid fallback.
    """
    t = df.time.to_numpy()
    days = t // 86400
    total = np.zeros((reps, int(days[-1] - days[0] + 1)))
    if trades.empty:
        return total
    rng = np.random.default_rng(seed)
    u = np.asarray(scale)
    fill = np.searchsorted(t, trades.fill_time.to_numpy())
    lengths = trades.bars.to_numpy(int)
    boundary = (fill[1:] + fill[:-1] + lengths[:-1]) // 2
    left = np.r_[2, boundary]
    right = np.r_[boundary, len(t)] - lengths
    if np.any(right < left) or np.any(t[fill] != trades.fill_time):
        raise ValueError("Calendrier incompatible avec les exécutions")
    entry = rng.integers(left, right + 1, size=(reps, len(fill)))

    # Detect gaps using the known calendar only. Price values never determine timing.
    def invalid(ix):
        z = u[ix - 2]
        return (t[ix + lengths - 1] - t[ix - 2] != (lengths + 1) * 60) | ~np.isfinite(z) | (z <= 0)

    for _ in range(8):
        bad = invalid(entry)
        if not bad.any():
            break
        entry[bad] = rng.integers(left, right + 1, size=entry.shape)[bad]
    entry = np.where(invalid(entry), fill, entry)
    if invalid(entry).any():
        raise ValueError("ATR ou minute d'exécution aléatoire manquante")
    end = entry + lengths - 1
    gross = (
        (df.close.to_numpy()[end] - df.open.to_numpy()[entry])
        * trades.side.to_numpy()[None, :]
        / u[entry - 2]
    )
    np.add.at(
        total,
        (np.arange(reps)[:, None], days[end] - days[0]),
        (gross - cost) * trades["size"].to_numpy(),
    )
    return total


def economic(df, sig, unit, seed, name, cost=0.1, **options):
    tr = simulate(df, sig, unit, cost=cost, source=name, **options)
    check_time(tr.decision_time, tr.decision_time, tr.fill_time)
    n = int((df.time.iloc[-1] - df.time.iloc[0]) // 60 + 1)
    record = diagnostics(tr, n)
    record.pop("rejections")
    random = matched(df, tr, unit, seed, cost=cost)
    actual = np.bincount(
        ((tr.exit_time.to_numpy() - 1) // 86400 - df.time.iloc[0] // 86400),
        weights=tr.net.to_numpy(),
        minlength=random.shape[1],
    )
    delta = actual - random.mean(0)
    record["random_net_day"] = float(random.sum(1).mean() * 1440 / n)
    record["excess_day"] = float(delta.sum() * 1440 / n)
    record.update({"paired_" + k: v for k, v in bootstrap(delta, seed=seed).items() if k != "mean"})
    return tr, record


def long_pair(job):
    from pathlib import Path

    import pandas as pd

    directory = Path(job["out"])
    frame = pd.read_parquet(directory / "m1.parquet")
    rows = []
    for item in job["items"]:
        yr = int(item["period"])
        first = int(pd.Timestamp(f"{yr}-01-01", tz="UTC").timestamp())
        end = int(pd.Timestamp(f"{yr + 1}-01-01", tz="UTC").timestamp())
        df = frame[(frame.time >= first - 60) & (frame.time < end)]
        tr = pd.read_parquet(directory / "trades" / f"{item['id']}.parquet")
        tr = tr.loc[tr.period == yr]
        baseline = matched(df, tr, df.atr.to_numpy(), int(item["seed"]))
        if df.time.iloc[0] < first:
            baseline = baseline[:, 1:]
        daily = np.bincount(
            (tr.exit_time.to_numpy(dtype=int) - 1 - first) // 86400,
            weights=tr.net.to_numpy(),
            minlength=baseline.shape[1],
        )
        test = bootstrap(
            daily - baseline.mean(0), seed=int(item["seed"]), reps=20000, comparisons=job["tests"]
        )
        rows.append(
            dict(
                id=item["id"],
                year=yr,
                profile=item["profile"],
                mode=item["mode"],
                net_day=daily.mean(),
                random_day=baseline.mean(),
                **test,
            )
        )
    return rows


def compare_long(out="artifacts/long"):
    from pathlib import Path

    import pandas as pd

    from .core import atomic
    from .hpc import parallel_map
    from .validation import holm

    directory = Path(out)
    trials = pd.read_csv(directory / "results.csv")
    items = trials.to_dict("records")
    parts = [{"out": str(out), "items": items[i::4], "tests": len(items)} for i in range(4)]
    rows = parallel_map(long_pair, parts, workers=4)
    results = pd.DataFrame([r for group in rows for r in group])
    results["p_holm"] = holm(results.p)
    atomic(directory / "paired.csv", lambda f: results.to_csv(f, index=False))
    return len(results)
