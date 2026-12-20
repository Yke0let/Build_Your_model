"""Relecture du lot 6 depuis ses pièces, sans appel aux routines de revue ou d'ajustement."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

A = Path("artifacts/v3_vol25")
R = A / "review"
pytestmark = pytest.mark.skipif(
    not (R / "results.json").exists(), reason="Preuves finales de revue requises"
)


def read(path):
    return json.loads(path.read_text())


def test_receipts():
    final = read(R / "results.json")
    assert final["valid"] is True
    last = json.loads((R / "journal.jsonl").read_text().splitlines()[-1])
    assert last["success"] and last["event"] == "close"
    for stage in ("forecasts", "clock", "cash"):
        marker = read(R / ".checkpoints" / (stage + ".json"))
        sources = {k: v for k, v in marker["key"]["inputs"].items() if k.startswith("src/")}
        for file, digest in {**sources, **marker["outputs"]}.items():
            assert hashlib.sha256(Path(file).read_bytes()).hexdigest() == digest
    units = pd.read_csv(R / "units.csv")
    assert units.unit.nunique() == len(units) == final["units"]
    x = pd.read_csv(R / "targets.csv")
    assert not x.duplicated(["side", "horizon"]).any()
    assert x.total.sum() == final["targets"]
    assert (x["last"] < 1735689600).all()
    np.testing.assert_array_equal(x.total, x.success + x.adverse + x.tie + x.expired + x.censored)


def test_recompute_daily_wealth():
    profile = read(R / "results.json")
    account = pd.read_csv(R / "accounts.csv")
    assert not account.duplicated(["scenario", "policy"]).any()
    assert len(account) == profile["policies"]
    assert account.orders.sum() == profile["order_checks"]
    assert account.decisions.sum() == profile["total_decisions"]
    df = pd.read_parquet(A / "main/daily.parquet")
    assert not df.duplicated(["policy", "day"]).any()
    primary = account[account.scenario == "main"].set_index("policy")
    for policy, b in df.groupby("policy"):
        b = b.sort_values("day")
        daily = (b.realized + b.latent).cumsum()
        np.testing.assert_allclose(daily, b.end_value, rtol=0, atol=1e-6)
        assert abs(daily.iloc[-1] - primary.loc[policy, "net"]) < 1e-6
        assert ((daily.cummax().clip(lower=0) - daily) <= b.drawdown + 1e-6).all()
    curves = pd.read_csv(R / "drawdowns.csv")
    assert (curves.delta > 1e-6).sum() == profile["calendar_corrections"]
    inactive = df[(~df.traded) & (df.exposure == 0) & (df.drawdown > 0)]
    assert len(inactive) > 0
    net = df[df.complete].pivot(index="day", columns="policy", values="net").dropna()
    assert len(net) == profile["complete_days"]
    f_i = net.FI - net.SI
    f_m = net.FM - net.SM
    alt = {
        "flexible_minus_strict": (f_i + f_m) / 2,
        "inversion_minus_hold": ((net.FI - net.FM) + (net.SI - net.SM)) / 2,
        "interaction": f_i - f_m,
    }
    for k, v in alt.items():
        assert abs(v.mean() - profile["effects"][k]) < 1e-9


def test_model_sensitivity():
    results = read(R / "results.json")
    report = pd.read_csv(R / "models.csv")
    assert len(report) == 4
    assert not report.duplicated(["year", "seed"]).any()
    totals = {"FP32": 0, "BF16": 0}
    for row in report.itertuples():
        folder = A / "models" / f"{row.year}-{row.seed}"
        perf = pd.read_parquet(folder / "precision.parquet")
        assert len(perf) == row.forecasts // 53 * 4
        epoch_set = pd.read_parquet(folder / "atelier.parquet", columns=["t"]).t.unique()
        assert not perf.duplicated(["t", "method", "side", "precision"]).any()
        for (name, dtype), part in perf.groupby(["method", "precision"]):
            p = part.pivot(
                index="t",
                columns="side",
                values=["p_cpu64", "p_gpu", "threshold", "signal_cpu64", "signal_gpu"],
            )
            np.testing.assert_array_equal(p.index, np.sort(epoch_set))
            for field, sig in (("p_cpu64", "signal_cpu64"), ("p_gpu", "signal_gpu")):
                v = p[field]
                threshold = p["threshold"]
                up = v[1] > threshold[1]
                dn = v[-1] > threshold[-1]
                result = up.astype(int) - dn.astype(int)
                both = up & dn
                result.loc[both] = np.sign(v.loc[both, 1] - v.loc[both, -1]).astype(int)
                for side in [-1, 1]:
                    np.testing.assert_array_equal(result, p[sig][side])
            changes = (p.signal_gpu[1] != p.signal_cpu64[1]).sum()
            assert changes == getattr(row, name + "_" + dtype)
            totals[dtype] += changes
    for k, n in totals.items():
        assert n == results[k.lower()]


def test_stopping_ledger():
    audit = read(R / "results.json")["sequential"]
    root = A / "sequential"
    x = pd.read_parquet(root / "samples.parquet")
    assert len(x) == audit["alerts"]
    assert not x.duplicated(["t", "policy"]).any()
    assert (x.t < x.closed_at).all()
    grouped = x.sort_values("t").groupby(["policy", "basket_id"])
    assert grouped.ngroups == audit["trajectories"]
    assert (grouped.terminal.sum() == 1).all() and grouped.terminal.last().all()
    assert grouped.closed_at.nunique().eq(1).all()
    fits = read(root / "train.json")
    assert len(fits) == audit["fits"]
    for fit in fits:
        t = int(pd.Timestamp(f"{fit['fold']}-01-01", tz="UTC").timestamp()) - 43 * 86400
        hist = x[x.closed_at < t]
        assert len(hist) == fit["n"] and hist.closed_at.max() == fit["last"] and t == fit["cut"]
        assert set(fit["features"]).isdisjoint(
            {"closed_at", "final_net", "hold", "stop", "exit_reason", "terminal"}
        )
    total = 0
    for path in root.glob("*/choices.parquet"):
        choices = pd.read_parquet(path)
        d = pd.read_parquet(
            path.parent / "decisions.parquet",
            columns=["alert", "fold", "t", "action", "basket_id", "side"],
        )
        decisions = d[d.alert & (d.fold >= 2023)]
        assert not choices.t.duplicated().any()
        for col in ("t", "side", "basket_id", "fold"):
            np.testing.assert_array_equal(choices[col], decisions[col])
        np.testing.assert_array_equal(choices.chosen, decisions.action)
        total += len(choices)
    assert total == audit["choices"]
