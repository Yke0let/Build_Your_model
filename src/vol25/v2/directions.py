"""Diagnostic exploratoire postérieur aux résultats, sans nouvelle sélection de modèle."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from vol25.core import atomic, table
from vol25.hpc import parallel_map

from .passage import plan
from .portfolio_engine import HORIZON, ledger, net_cents
from .runner import Campaign
from .units import exact


def replay(t, p, sig, idx):
    # Le mode 0 du grand livre est le maintien jusqu'à invalidation ou échéance.
    # Il ne lit ni les commandes, ni les scores, ni le modèle d'arrêt.
    rows, _ = ledger(
        t, p, np.zeros((1, 2)), sig, idx, 0, np.zeros((1, 3), np.int8), np.zeros((0, 5)), HORIZON
    )
    value = net_cents(rows[:, 4].sum(), len(rows)) / 100
    minutes = ((rows[:, 12] - t[rows[:, 1]]) // 60).sum()
    return value, minutes, len(rows)


def group(job):
    root, year, seed, names, reps = job
    folder = Path(str(year)) / str(seed)
    with np.load(root / "splits" / f"{year}.npz") as d:
        ix = d["test"]
    bars = pd.read_parquet(root / "bars.parquet").iloc[ix]
    t = bars.time.to_numpy(np.int64).copy()
    p = np.ascontiguousarray(exact(bars[["open", "high", "low", "close"]].to_numpy()))
    decisions = pd.read_parquet(root / "scores" / folder / "signals.parquet", columns=names)
    report = pd.read_parquet(root / "portfolio" / folder / "results.parquet").set_index("name")
    trades = pd.read_parquet(root / "portfolio" / folder / "trades.parquet")
    idx = np.arange(len(t))
    result = []
    draws = []
    for name in names:
        sig = np.ascontiguousarray(decisions[name].to_numpy(np.int8))
        actual, minutes, n = replay(t, p, sig, idx)
        ref = report.loc[name]
        days = int(ref.days)
        np.testing.assert_allclose(
            [actual, minutes / (days * 1440), n], [ref.net, ref.exposure, ref.trades], atol=1e-7
        )
        tr = trades.loc[trades.name.eq(name)]
        np.testing.assert_allclose(tr.side * (tr.exit_price - tr.entry_price), tr.gross, atol=1e-7)
        np.testing.assert_array_equal(sig[tr.decision], tr.side)
        np.testing.assert_array_equal(t[tr.decision] + 120, tr.fill_time)
        candidates = np.flatnonzero(sig)
        # Séquence de tirages indépendante de la direction et des prix réalisés.
        rng = np.random.default_rng([42, year, seed])
        alt = np.zeros_like(sig)
        sim = np.empty((reps, 3))
        for i in range(reps):
            alt[candidates] = 2 * rng.integers(0, 2, size=len(candidates), dtype=np.int8) - 1
            sim[i] = replay(t, p, alt, idx)
        base = {"year": year, "seed": seed, "name": name}
        draws.append(
            pd.DataFrame(sim, columns=["net", "minutes", "trades"]).assign(**base, draw=np.arange(reps))
        )
        q = np.quantile(sim[:, 0] / days, [0.025, 0.5, 0.975])
        result.append(
            {
                **base,
                "n": n,
                "up_trades": int((tr.side > 0).sum()),
                "observed": actual / days,
                "exposure": minutes / (days * 1440),
                "random_exposure": sim[:, 1].mean() / (days * 1440),
                "random_trades": sim[:, 2].mean(),
                "draws": reps,
                "random_p025": q[0],
                "random_p50": q[1],
                "random_p975": q[2],
                "above": np.mean(sim[:, 0] >= actual),
                "positive": np.mean(sim[:, 0] > 0),
            }
        )
    return result, pd.concat(draws, ignore_index=True)


def run(root, profile, out):
    cfg = plan()[profile]
    names = pd.read_csv(root / "portfolio/results.csv").name
    rules = sorted(set(names[names.str.startswith("rule_")]))
    jobs = []
    for year in cfg["folds"]:
        for seed in cfg["seeds"]:
            batch = ["consensus", "with_neighbors"]
            if seed == cfg["seeds"][0]:
                batch.extend(["v1_32", "native_32", *rules])
            for i in range(0, len(batch), 3):
                jobs.append((root, year, seed, batch[i : i + 3], 256 if profile == "research" else 32))
    output = parallel_map(group, jobs, workers=min(8, len(jobs)))
    table(out / "draws.parquet", pd.concat([d for _, d in output], ignore_index=True))
    summary = pd.DataFrame([r for rows, _ in output for r in rows])
    atomic(out / "summary.csv", lambda p: summary.to_csv(p, index=False))
    print(len(summary), "scénarios contrôlés", summary.draws.sum(), "simulations")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--profile", choices=["smoke", "research"], required=True)
    profile = cli.parse_args().profile
    root = Path("artifacts/v2_16000") / profile
    out = root.parent / "directions" / profile
    sources = [
        Path(__file__),
        Path(__file__).with_name("portfolio_engine.py"),
        Path(__file__).with_name("units.py"),
        "docs/v2_16000/protocole.json",
        root / "bars.parquet",
        root / "splits",
        root / "portfolio/results.csv",
    ]
    for year in plan()[profile]["folds"]:
        for seed in plan()[profile]["seeds"]:
            folder = Path(str(year)) / str(seed)
            sources.extend(
                [
                    root / "scores" / folder / "signals.parquet",
                    root / "portfolio" / folder / "trades.parquet",
                    root / "portfolio" / folder / "results.parquet",
                ]
            )
    with Campaign(out) as manager:
        manager.stage(
            "directions",
            lambda: run(root, profile, out),
            inputs=sources,
            outputs=[out / "summary.csv", out / "draws.parquet"],
        )


if __name__ == "__main__":
    main()
