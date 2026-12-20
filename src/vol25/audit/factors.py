"""Audit V2.2. Lancer avec python -m vol25.audit.factors, sans apprentissage."""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from vol25.core import RESERVED, atomic, epoch, save, sha, table
from vol25.hpc import parallel_map
from vol25.v2.portfolio_engine import HORIZON, REASONS, ledger, net_cents
from vol25.v2.runner import Campaign
from vol25.v2.units import exact
from vol25.validation import holm

from .factors_kernel import execute, factors, trajectories

ARCHIVE = Path("artifacts/v2_16000")
ROOT = ARCHIVE / "research"
OLD = ARCHIVE / "directions/research"
DEST = ARCHIVE / "audit_attribution/factors"
FREEZE = Path("docs/audit_attribution/PROTOCOLE.md")
MARK = OLD / ".checkpoints/directions.json"
SOURCES = [
    Path(__file__),
    Path(__file__).with_name("factors_kernel.py"),
    "src/vol25/validation.py",
    "src/vol25/hpc.py",
    "src/vol25/v2/barriers.py",
    "src/vol25/v2/runner.py",
    "src/vol25/core.py",
    FREEZE,
    FREEZE.with_suffix(".sha256"),
    DEST / "method.md",
    DEST / "method.sha256",
    MARK,
]
NAMES = ["consensus", "rule_breakout"]
YEARS = (2023, 2024)
SEEDS = (42, 137)


def verify():
    for param in (FREEZE, DEST / "method.md"):
        if sha(param) != param.with_suffix(".sha256").read_text().split()[0]:
            raise ValueError(f"Protocole non conforme {param}")
    records = json.loads(MARK.read_text())
    files = {k: v for k, v in (records["key"]["inputs"] | records["outputs"]).items() if v != "dir"}
    for f, digest in files.items():
        if sha(f) != digest:
            raise ValueError(f"Archive différente {f}")
    return [*SOURCES, *files]


def csv(filename, df):
    atomic(DEST / filename, lambda f: df.to_csv(f, index=False))


def paths(year, seed):
    if year not in YEARS or seed not in SEEDS:
        raise ValueError("Pli interdit")
    subset = Path(str(year)) / str(seed)
    return ROOT / "scores" / subset / "signals.parquet", ROOT / "portfolio" / subset


def load(year, seed, names):
    signals, folder = paths(year, seed)
    start = epoch(f"{year}-01-01")
    stop = min(RESERVED, epoch(f"{year + 1}-01-01"))
    days = (stop - start) // 86400
    bars = pd.read_parquet(
        ROOT / "bars.parquet",
        columns=["time", "open", "high", "low", "close"],
        filters=[("time", ">=", start - 60), ("time", "<", stop - 60)],
    )
    t = bars.time.to_numpy(np.int64).copy()
    if not (
        len(t) > 2 and t[0] + 60 == start and t[-1] + 60 < stop <= RESERVED and np.min(np.diff(t)) >= 60
    ):
        raise ValueError("Horloge hors pli")
    p = np.ascontiguousarray(exact(bars[["open", "high", "low", "close"]].to_numpy()))
    sig = pd.read_parquet(signals, columns=names)
    if len(sig) != len(bars) or not sig.isin([-1, 0, 1]).all().all():
        raise ValueError("Dimensions de signaux incohérentes")
    trades = pd.read_parquet(folder / "trades.parquet")
    eco = pd.read_parquet(folder / "results.parquet").set_index("name")
    with np.load(ROOT / "splits" / f"{year}.npz") as data:
        if len(data["test"]) != len(sig) or not np.all(np.diff(data["test"]) == 1):
            raise ValueError("Coupe différente de la campagne")
    if not eco.days.eq(days).all():
        raise ValueError("Dénominateur différent")
    return t, p, sig, trades, eco, days


def moments(x):
    x = np.asarray(x, dtype=float)
    q = np.quantile(x, [0.05, 0.50, 0.95])
    sd = x.std()
    return {
        "mean": x.mean(),
        "p05": q[0],
        "p50": q[1],
        "p95": q[2],
        "minimum": x.min(),
        "maximum": x.max(),
        "skew": np.mean(((x - x.mean()) / sd) ** 3) if sd > 0 else np.nan,
    }


def describe(ref, draws, observed, tape, days, minutes):
    values = draws.net_day.to_numpy()
    exposure = minutes / (1440 * days)
    around = np.abs(draws.exposure.to_numpy() - exposure) <= 0.01 + 1.0e-14
    normalized = values[draws.exposure > 0] * exposure / draws.exposure.to_numpy()[draws.exposure > 0]
    return {
        **ref,
        **moments(values),
        "days": days,
        "observed": observed,
        "draws": len(draws),
        "n": len(tape),
        "up_trades": int((tape.side > 0).sum()),
        "exposure": exposure,
        "random_exposure": draws.exposure.mean(),
        "random_trades": draws.trades.mean(),
        "random_up_share": draws.up_trades.sum() / draws.trades.sum(),
        "above": np.mean(values >= observed),
        "positive": np.mean(values > 0),
        "positive_n": int((values > 0).sum()),
        "above_n": int((values >= observed).sum()),
        "rank": int(1 + (values > observed).sum()),
        "percentile": np.mean(values < observed),
        "matched_n": around.sum(),
        "matched_gap": observed - values[around].mean() if around.any() else np.nan,
        "matched_exposure": draws.exposure.to_numpy()[around].mean() if around.any() else np.nan,
        "normalized_gap": observed - normalized.mean() if len(normalized) else np.nan,
        "obs_without_best": observed - tape.net.max() / days,
        "obs_without_worst": observed - tape.net.min() / days,
        "obs_trade_skew": moments(tape.net)["skew"],
        "random_without_best": draws.without_best.mean(),
        "random_without_worst": draws.without_worst.mean(),
    }


def _ledger(t, p, sig, idx):
    return ledger(
        t, p, np.zeros((1, 2)), sig, idx, 0, np.zeros((1, 3), np.int8), np.zeros((0, 5)), HORIZON
    )[0]


def legacy_job(job):
    """Algorithme de directions.group, avec identifiant par tirage et journal par position."""
    year, seed, names = job
    t, p, sig, trades, eco, days = load(year, seed, names)
    idx = np.arange(len(t))
    summaries = []
    experiments = []
    ledgers = []
    for name in names:
        ref = {"year": year, "seed": seed, "name": name}
        tape = trades.loc[trades.name.eq(name)]
        source = sig[name].to_numpy(np.int8).copy()
        baseline = _ledger(t, p, source, idx)
        # Une égalité de total ne suffit pas si deux erreurs se compensent.
        for j, col in ((0, "decision"), (1, "a"), (2, "b"), (3, "side"), (12, "exit_time")):
            np.testing.assert_array_equal(baseline[:, j], tape[col].to_numpy())
        np.testing.assert_array_equal(baseline[:, 4], exact(tape.gross.to_numpy()))
        np.testing.assert_array_equal(net_cents(baseline[:, 4]), exact(tape.net.to_numpy()))
        observed = net_cents(baseline[:, 4].sum(), len(tape)) / 100 / days
        np.testing.assert_allclose(observed, eco.loc[name, "net_per_day"], rtol=0, atol=1e-7)
        candidates = np.flatnonzero(source)
        rng = np.random.default_rng([42, year, seed])
        alt = np.zeros_like(source)
        sims = []
        journal = []
        for draw in range(256):
            alt[candidates] = 2 * rng.integers(0, 2, size=len(candidates), dtype=np.int8) - 1
            rows = _ledger(t, p, alt, idx)
            net = net_cents(rows[:, 4])
            total = net.sum() / 100
            minutes = ((rows[:, 12] - t[rows[:, 1]]) // 60).sum()
            sims.append(
                {
                    "draw": draw,
                    "net": total,
                    "net_day": total / days,
                    "minutes": minutes,
                    "exposure": minutes / (days * 1440),
                    "trades": len(rows),
                    "up_trades": np.sum(rows[:, 3] == 1),
                    "up_alerts": np.sum(alt[candidates] > 0),
                    "alerts": len(candidates),
                    "without_best": (total - net.max(initial=0) / 100) / days,
                    "without_worst": (total - net.min(initial=0) / 100) / days,
                }
            )
            journal.append(
                np.column_stack(
                    (
                        np.full(len(rows), draw),
                        np.arange(len(rows)),
                        rows[:, 0],
                        rows[:, 3],
                        t[rows[:, 0]] + 60,
                        t[rows[:, 1]],
                        rows[:, 12],
                        p[rows[:, 1], 0],
                        rows[:, 4],
                        rows[:, 5],
                    )
                )
            )
        frame = pd.DataFrame(sims).assign(**ref)
        records = pd.DataFrame(
            np.vstack(journal),
            columns=[
                "draw",
                "trade",
                "decision",
                "side",
                "decision_time",
                "fill_time",
                "exit_time",
                "entry_cents",
                "gross_cents",
                "code",
            ],
        )
        records["net"] = net_cents(records.gross_cents.to_numpy()) / 100
        records["exit_cents"] = records.entry_cents + records.side * records.gross_cents
        records["reason"] = np.asarray(REASONS)[records.pop("code").to_numpy()]
        ledgers.append(records.assign(**ref))
        summaries.append(describe(ref, frame, observed, tape, days, int(tape.bars.sum())))
        experiments.append(frame)
    return summaries, pd.concat(experiments, ignore_index=True), pd.concat(ledgers, ignore_index=True)


def contracts():
    eco = pd.read_csv(ROOT / "portfolio/results.csv")
    profits = eco.pivot(index="name", columns=["year", "seed"], values="net")
    positive = profits.loc[(profits > 0).all(axis=1)].sort_index()
    if (
        len(positive) != 11
        or not positive.index.str.startswith("rule_").sum() == 10
        or "v1_32" not in positive.index
    ):
        raise ValueError("Liste des onze témoins non reproduite")
    return positive.index.to_list()


def compare_rules(names):
    """Dates et sens des signaux, puis recouvrements de positions sur l'horloge UTC."""
    profits = pd.read_csv(ROOT / "portfolio/results.csv")
    csv("positives.csv", profits.loc[profits.name.isin(names)])
    overlap = []
    for year in YEARS:
        t, _, sig, tape, _, days = load(year, 42, names)
        signals2, folder2 = paths(year, 137)
        second = pd.read_parquet(signals2, columns=names)
        other = pd.read_parquet(folder2 / "trades.parquet")
        holdings = {}
        positions = {}
        for name in names:
            np.testing.assert_array_equal(sig[name], second[name])
            part = tape.loc[tape.name.eq(name)]
            subset = other.loc[other.name.eq(name)]
            cols = ["decision_time", "fill_time", "side", "exit_time", "gross", "net"]
            np.testing.assert_array_equal(part[cols].to_numpy(), subset[cols].to_numpy())
            holdings[name] = set(zip(part.fill_time, part.side, strict=True))
            pos = np.zeros(days * 1440, dtype=np.int8)
            origin = (int(t[0]) + 60) // 60
            for item in part.itertuples():
                lo, hi = item.fill_time // 60 - origin, item.exit_time // 60 - origin
                if lo < 0 or hi > len(pos) or lo >= hi or pos[lo:hi].any():
                    raise ValueError("Position hors calendrier ou chevauchante")
                pos[lo:hi] = item.side
            positions[name] = pos
        for left, right in combinations(names, 2):
            a, b = sig[left].to_numpy(), sig[right].to_numpy()
            both = (a != 0) & (b != 0)
            jointly = (positions[left] != 0) & (positions[right] != 0)
            same_pos = jointly & (positions[left] == positions[right])
            common_dates = {i for i, _ in holdings[left]} & {i for i, _ in holdings[right]}
            overlap.append(
                {
                    "year": year,
                    "seed": 42,
                    "left": left,
                    "right": right,
                    "decisions": len(a),
                    "all_equal": np.mean(a == b),
                    "alerts_a": np.count_nonzero(a),
                    "alerts_b": np.count_nonzero(b),
                    "common_dates": both.sum(),
                    "same_side_alerts": np.sum(both & (a == b)),
                    "alert_jaccard": both.sum() / np.sum((a != 0) | (b != 0)),
                    "direction_agree": np.mean(a[both] == b[both]) if both.any() else np.nan,
                    "entry_dates": len(common_dates),
                    "entry_same_side": len(holdings[left] & holdings[right]),
                    "entry_jaccard": len(holdings[left] & holdings[right])
                    / len(holdings[left] | holdings[right]),
                    "minutes": days * 1440,
                    "common_minutes": jointly.sum(),
                    "same_side_minutes": same_pos.sum(),
                    "opposite_minutes": (jointly & ~same_pos).sum(),
                    "position_agree": same_pos.sum() / jointly.sum() if jointly.any() else np.nan,
                }
            )
    csv("redundancy.csv", pd.DataFrame(overlap))


def legacy():
    positive = contracts()
    compare_rules(positive)
    jobs = []
    for y in YEARS:
        for seed in SEEDS:
            names = ["consensus", "with_neighbors"]
            if seed == 42:
                names += ["v1_32", "native_32", *[m for m in positive if m.startswith("rule_")]]
            for j in range(0, len(names), 3):
                jobs.append((y, seed, names[j : j + 3]))
    # Compiler une fois les signatures sur le processus parent avant tout accès
    # parallèle aux index de cache Numba du stockage partagé.
    t = np.arange(12, dtype=np.int64) * 60
    p = np.full((12, 4), 1_000_000, dtype=np.int64)
    _ledger(t, p, np.ones(len(t), np.int8), np.arange(len(t)))
    net_cents(p[:, 0])
    net_cents(np.arange(12, dtype=np.int64))
    net_cents(np.int64(0), 1)
    pieces = parallel_map(legacy_job, jobs, workers=6)
    summary = pd.DataFrame([s for rows, _, _ in pieces for s in rows])
    draws = pd.concat([x for _, x, _ in pieces], ignore_index=True)
    ledger_all = pd.concat([x for _, _, x in pieces], ignore_index=True)
    ref = pd.read_parquet(OLD / "draws.parquet")
    k = ["year", "seed", "name", "draw"]
    observed = draws.set_index(k).sort_index()
    expected = ref.set_index(k).sort_index()
    pd.testing.assert_frame_equal(
        observed[expected.columns], expected, check_dtype=False, check_exact=True
    )
    if len(draws) != 8192 or observed.index.has_duplicates or len(ledger_all) != draws.trades.sum():
        raise ValueError("Multiplicité des tirages")
    np.testing.assert_allclose(ledger_all.groupby(k).net.sum(), observed.net, rtol=0, atol=1e-6)
    checks = summary.set_index(k[:3]).sort_index()
    v2 = pd.read_csv(OLD / "summary.csv").set_index(k[:3]).sort_index()
    for key in [
        "n",
        "draws",
        "observed",
        "exposure",
        "above",
        "positive",
        "random_trades",
        "random_exposure",
    ]:
        np.testing.assert_allclose(checks[key], v2[key], rtol=0, atol=1e-7)
    csv("legacy.csv", summary)
    csv("draws.csv", draws)
    table(DEST / "draw_trades.parquet", ledger_all)
    save(
        DEST / "parity.json",
        {
            "source": str(MARK),
            "draws": len(draws),
            "identical": len(draws),
            "trades": len(ledger_all),
            "strategies": len(summary),
            "positive_all": positive,
            "seed_decisions_and_trades_identical": True,
        },
    )


def factor_job(job):
    year, seed, name = job
    base = {"year": year, "seed": seed, "name": name}
    t, p, sig, trades, eco, days = load(year, seed, [name])
    output = factors(t, p, sig[name].to_numpy(np.int8), base, days)
    frame = output[3]
    true = frame.query("timing=='observed' and direction=='observed' and exit=='hold'")
    archived = trades[trades.name == name]
    for col in ("decision", "decision_time", "fill_time", "side", "exit_time", "reason", "net"):
        np.testing.assert_array_equal(true[col].to_numpy(), archived[col].to_numpy())
    np.testing.assert_array_equal(true.entry_cents, exact(archived.entry_price.to_numpy()))
    np.testing.assert_array_equal(true.exit_cents, exact(archived.exit_price.to_numpy()))
    np.testing.assert_allclose(true.net.sum(), eco.loc[name, "net"], rtol=0, atol=1e-6)
    return output


def attribution():
    jobs = [
        (year, seed, name)
        for year in YEARS
        for name in NAMES
        for seed in SEEDS
        if seed == 42 or name == "consensus"
    ]
    t = np.arange(12, dtype=np.int64) * 60
    p = np.full((12, 4), 1_000_000, dtype=np.int64)
    sample, _, _ = execute(t, trajectories(t, p), np.arange(len(t)), np.ones(len(t), np.int8), 0, True)
    net_cents(sample[:, 2])
    net_cents(np.arange(12, dtype=np.int64))
    out = parallel_map(factor_job, jobs, workers=6)
    grid, contrasts, sim = [pd.DataFrame([row for result in out for row in result[i]]) for i in range(3)]
    keys = ["year", "seed", "name", "mode", "timing", "direction", "exit"]
    if (
        len(grid) != 96
        or len(contrasts) != 72
        or grid.duplicated(keys).any()
        or grid.identified.sum() != 72
    ):
        raise ValueError("Grille factorielle incomplète")
    if not np.allclose(sim.net_day, sim.gross_day - sim.fee_day):
        raise ValueError("Montant net erroné")
    valid = contrasts.p.notna()
    contrasts.loc[valid, "holm"] = holm(contrasts.loc[valid, "p"])
    csv("grid.csv", grid)
    csv("contrasts.csv", contrasts)
    csv("factor_draws.csv", sim)
    table(DEST / "factor_trades.parquet", pd.concat([r[3] for r in out], ignore_index=True))
    table(DEST / "factor_daily.parquet", pd.concat([r[4] for r in out], ignore_index=True))


def main():
    with Campaign(DEST) as campaign:
        deps = verify()
        for name, fn, outputs in [
            (
                "legacy",
                legacy,
                "draws.csv legacy.csv draw_trades.parquet positives.csv redundancy.csv parity.json",
            ),
            (
                "attribution",
                attribution,
                "grid.csv contrasts.csv factor_draws.csv factor_trades.parquet factor_daily.parquet",
            ),
        ]:
            print(name, flush=True)
            campaign.stage(name, fn, inputs=deps, outputs=[DEST / v for v in outputs.split()])
    print("OK V2.2 facteurs", flush=True)


if __name__ == "__main__":
    main()
