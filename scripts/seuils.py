"""Sensibilité préspécifiée du seuil du consensus annuel sans apprentissage."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from vol25.core import RESERVED, atomic, epoch, save, sha, table
from vol25.data import load_m1
from vol25.economy import matched
from vol25.hpc import parallel_map
from vol25.sim import diagnostics, simulate
from vol25.validation import bootstrap, classification, holm

ROOT = Path("artifacts")
DEST = ROOT / "seuils"
PLAN = DEST / "protocole.json"
ANNUAL = ROOT / "annuel-v1"
RISK = ROOT / "risque_annuel"
FROZEN = ROOT / "recherche-v2"
MULTIPLIERS = (0.9, 1.0, 1.1, 1.2)


def read(path):
    return json.loads(path.read_text())


def checked(path, digest):
    if sha(path) != digest:
        raise ValueError(f"Empreinte incohérente {path}")


def bounds(year):
    if year not in (2023, 2024):
        raise ValueError("Période interdite")
    start, stop = epoch(f"{year}-01-01"), epoch(f"{year + 1}-01-01")
    if stop > RESERVED:
        raise ValueError("Test réservé")
    return start, stop, (stop - start) // 86400


def alert(prob, u, threshold, multiplier):
    if multiplier not in MULTIPLIERS or not 0 <= threshold <= 1:
        raise ValueError("Seuil hors protocole")
    if (
        prob.shape != (len(u), 3)
        or not np.isfinite(prob).all()
        or (prob < 0).any()
        or not np.allclose(prob.sum(1), 1, atol=1e-8, rtol=0)
    ):
        raise ValueError("Probabilités invalides")
    ok = (np.maximum(prob[:, 0], prob[:, 2]) > threshold * multiplier) & np.isfinite(u) & (u > 0)
    return np.where(ok, np.sign(prob[:, 2] - prob[:, 0]), 0).astype(np.int8)


def parity(row, reference):
    keys = set(row) & set(reference) - {"lower_simultaneous", "p_holm"}
    for key in sorted(keys):
        if key == "name":
            continue
        value = np.nan if row[key] is None else row[key]
        np.testing.assert_allclose(
            value, reference[key], rtol=1e-10, atol=1e-10, equal_nan=True, err_msg=key
        )


def run_block(job):
    year, seed = job
    start, stop, days = bounds(year)
    suffix = Path(str(year)) / str(seed)
    base = ANNUAL / suffix
    path = RISK / suffix / "detector.parquet"
    records = read(RISK / "summary.json")["blocks"]
    block = next(r for r in records if (r["year"], r["seed"]) == job)
    checked(path, block["files"][path.name])
    info = read(base / "complete.json")
    if info not in read(ANNUAL / "summary.json")["tasks"]:
        raise ValueError("Pli annuel inconnu")
    for file in ("signals.parquet", "outcomes.parquet", "trades.parquet"):
        checked(base / file, info["files"][file])
    th = FROZEN / f"{year}-01-01" / str(seed) / "thresholds.json"
    checked(th, read(FROZEN / "frozen.json")["files"][str(th.relative_to(FROZEN))])
    threshold = read(th)["stacking"]
    det = pd.read_parquet(
        path,
        columns=[
            "decision_time",
            "available_at",
            "train_cutoff",
            "seed",
            "down",
            "neutral",
            "up",
            "scale_at_decision",
            "signal",
        ],
    )
    bars = load_m1("Data", start - 86400, stop - 60)
    bars = bars.loc[bars.time + 60 >= start].reset_index(drop=True)
    t = bars.time.to_numpy() + 60
    np.testing.assert_array_equal(det.decision_time, t)
    if (
        not (det.available_at <= t).all()
        or not det.seed.eq(seed).all()
        or not det.train_cutoff.eq(start).all()
    ):
        raise ValueError("Décisions non admissibles")
    prob = det[["down", "neutral", "up"]].to_numpy()
    u = det.scale_at_decision.to_numpy()
    sigs = {m: alert(prob, u, threshold, m) for m in MULTIPLIERS}
    np.testing.assert_array_equal(sigs[1.0], det.signal)
    np.testing.assert_array_equal(
        sigs[1.0], pd.read_parquet(base / "signals.parquet", columns=["stacking"]).stacking
    )
    out = DEST / suffix
    out.mkdir(parents=True, exist_ok=True)
    table(
        out / "signals.parquet",
        pd.DataFrame({"decision_time": t, **{f"x{m:.1f}": v for m, v in sigs.items()}}),
    )
    lab = pd.read_parquet(
        base / "outcomes.parquet",
        columns=["decision_time", "scale", "episode_id", "y", "down_minutes", "up_minutes"],
    )
    np.testing.assert_array_equal(lab.decision_time, t)
    np.testing.assert_array_equal(lab.scale, u)
    y = lab.y.fillna(-2).to_numpy(int) + 1
    lead = {0: lab.down_minutes.to_numpy(), 2: lab.up_minutes.to_numpy()}
    ref = (
        pd.read_csv(ANNUAL / "results.csv")
        .set_index(["year", "seed", "name"])
        .loc[(year, seed, "stacking")]
        .to_dict()
    )
    rows, logs, paired = [], [], {}
    for factor, sig in sigs.items():
        metrics, _ = classification(y, prob, lab.episode_id, sig, days, lead)
        tr = simulate(bars, sig, u, cost=0.1, source="stacking")
        risk = diagnostics(tr, days * 1440)
        risk.pop("rejections")
        tr.attrs.clear()
        baseline = matched(bars, tr, u, seed, reps=32, cost=0.1).mean(0)
        if bars.time.iloc[0] < start:
            if baseline[0] != 0:
                raise ValueError("Sortie avant le pli")
            baseline = baseline[1:]
        baseline = np.pad(baseline, (0, days - len(baseline)))
        actual = np.bincount(
            (tr.exit_time.to_numpy() - 1 - start) // 86400, weights=tr.net.to_numpy(), minlength=days
        )
        diff = actual - baseline
        paired[f"x{factor:.1f}"] = diff
        row = {
            "year": year,
            "seed": seed,
            "multiplier": factor,
            "threshold": threshold * factor,
            "alerts_up": int((sig > 0).sum()),
            "alerts_down": int((sig < 0).sum()),
            "abstentions": int((sig == 0).sum()),
            "abstention_rate": float((sig == 0).mean()),
            "no_trades": not len(tr),
            "random_net_day": baseline.mean(),
            "stress_net": risk["gross"] - len(tr) * 0.2,
            **risk,
            **metrics,
            **bootstrap(diff, 7, seed, 50000, 16),
        }
        if factor == 1:
            parity(row, ref)
            expected = pd.read_parquet(base / "trades.parquet", filters=[("source", "==", "stacking")])
            pd.testing.assert_frame_equal(tr, expected.reset_index(drop=True), check_exact=True)
        rows.append(row)
        logs.append(tr.assign(multiplier=factor))
    table(out / "trades.parquet", pd.concat(logs, ignore_index=True))
    table(out / "paired.parquet", pd.DataFrame({"day_utc": start + 86400 * np.arange(days), **paired}))
    return rows


def main():
    plan = read(PLAN)
    if (
        plan["years"],
        plan["seeds"],
        tuple(plan["multipliers"]),
        plan["cost"],
        plan["stress"],
        plan["block"],
        plan["reps"],
        plan["method"],
        plan["source"],
    ) != ([2023, 2024], [42, 137], MULTIPLIERS, 0.1, 0.2, 7, 50000, "stacking", "annuel-v1"):
        raise ValueError("Protocole modifié")
    checked(FROZEN / "frozen.json", read(Path("docs/ANNUEL.json"))["manifest"])
    jobs = [(yr, s) for yr in plan["years"] for s in plan["seeds"]]
    results = parallel_map(run_block, jobs, workers=2)
    df = pd.DataFrame([r for group in results for r in group])
    df["p_holm"] = holm(df.p)
    atomic(DEST / "results.csv", lambda tmp: df.to_csv(tmp, index=False))
    subset = df.groupby("multiplier")[
        ["alerts_up", "alerts_down", "abstentions", "n", "trades", "net", "stress_net"]
    ].sum()
    print(subset.to_string(), flush=True)
    print(df[["year", "seed", "multiplier", "net", "mean", "p_holm"]].to_string(index=False))
    src = [
        Path(__file__),
        PLAN,
        ANNUAL / "results.csv",
        ANNUAL / "summary.json",
        RISK / "summary.json",
        FROZEN / "frozen.json",
    ]
    outputs = [DEST / "results.csv", *sorted(DEST.glob("*/*/*.parquet"))]
    save(
        DEST / "summary.json",
        {
            "id": plan["id"],
            "checks_x1": 4,
            "selection": None,
            "aggregate": subset.reset_index().to_dict("records"),
            "inputs": {str(f): sha(f) for f in src},
            "outputs": {str(f): sha(f) for f in outputs},
        },
    )


if __name__ == "__main__":
    main()
