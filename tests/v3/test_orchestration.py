"""Invariants complémentaires du calendrier, de la référence et des politiques d’arrêt."""

import json

import numpy as np
import pandas as pd
import pytest

from vol25.core import epoch
from vol25.v3 import engine
from vol25.v3.controls import jobs
from vol25.v3.grid import IDS, M, P
from vol25.v3.operation import PARTS, check_processes
from vol25.v3.paths import LIMIT, PLAN, A, C, authorize, bars, read
from vol25.v3.reference import held_returns, observations
from vol25.v3.sequential import FEATURES, regression, tensors


def window(n=36 * 240):
    t = epoch("2020-10-01") + np.arange(n) * 60
    c = 410000 + np.arange(n) * 0.5
    return pd.DataFrame({"time": t, "high": c + 2, "low": c - 2, "open": c - 1, "close": c})


def test_incomplete_and_visible():
    b = window()
    t = b.time.iat[-241] + 60
    actual = observations(b)
    later = b.copy()
    later.loc[later.time >= t, ["open", "high", "low", "close"]] += 30000.0
    mutated = observations(later)
    pd.testing.assert_frame_equal(actual[actual.t <= t], mutated[mutated.t <= t])
    assert (actual[actual.t > t].price != mutated[mutated.t > t].price).all()
    gap = observations(b.drop(index=b.index[-290]))
    assert not gap.loc[gap.t.eq(t), "valid"].iloc[0]
    assert (gap.loc[gap.t.between(t, t + 360), "signal"] == 0).all()


def test_mark_before_target():
    b = window(1000)
    i = np.array([239, 479, 719])
    trend = np.array([0, -1, 0])
    up = np.rint(b.open.to_numpy() * 100).astype("i8")
    cl = up + 100
    ts = b.time.to_numpy()
    g = np.full(len(b), len(b))
    for side in [1, -1]:
        r, ends = held_returns(ts, up, cl, i, trend * side, g, side)
        assert r[0] == (up[481] - up[241]) / 100 * side - 100
        assert ends[0] == ts[481] and np.isnan(r[-1])


def test_no_training_implicit():
    with pytest.raises(PermissionError):
        authorize("default")
    with pytest.raises(ValueError):
        bars(LIMIT + 60)
    assert "research" not in PARTS["pilot"]
    assert len(jobs()) == len(set(jobs())) == 238
    assert engine.validate_registry(read(PLAN)) == IDS
    assert all(q["pid"] > 0 for q in check_processes())


def test_future_negative_control():
    b = window()
    before = b.close.shift(-1)
    idx = len(b) - 10
    b.loc[idx + 1, "close"] += 10
    with pytest.raises(AssertionError):
        pd.testing.assert_series_equal(before.iloc[: idx + 1], b.close.shift(-1).iloc[: idx + 1])


def test_regression_direction():
    def fit(value):
        frame = pd.DataFrame(
            dict(t=np.arange(16), terminal=True, hold=value, stop=0, **{k: 0 for k in FEATURES})
        )
        w = regression(*tensors(frame))
        return float(w[0, 0] - w[0, 1])

    assert fit(100) > 0 > fit(-100)


def test_market():
    m = pd.read_parquet(A / "market/labels.parquet")
    assert len(m) == 20054
    assert (m.label_end < LIMIT).all()
    assert (m.fill_time + m.observed.astype("int64") * 60 < LIMIT).all()
    assert (m.first_adverse <= m.observed).all() and (m.first_target <= m.observed).all()
    assert (m.loc[m.status.ne(1), "episode"] == -1).all()
    diag = pd.read_csv(A / "market/calibration.csv")
    starts = diag.fold.map(lambda y: epoch(f"{y}-01-01"))
    assert ((diag.latest < starts) | diag.latest.isna()).all()
    assert ((diag.last_edge < starts) | diag.last_edge.isna()).all()


def test_effective_pilot():
    v = read(P / "validation.json")
    assert v["valid"] and v["checks"] == 207 and v["scanner"]
    assert all(r["identical"] for r in v["resume"])
    p = pd.read_csv(P / "inspection.csv")
    assert set(p.rep) == {"pointed", "closed"} and set(p.policy) == set(IDS)
    manual = pd.read_csv(P / "imposed.csv")
    assert manual.imposed.all() and manual.groupby("state_id").equity.nunique().max() == 1
    rev = manual[manual.reverse]
    assert (rev.reanalysis > rev.liquidation_time).all()
    assert (rev.next_entry > rev.reanalysis).all()
    assert set(manual.branch) == {"I", "M", "E", "N", "F", "S", "ajout imposé", "delay", "confirm"}
    real = manual.query('id=="B6" and branch in ["S","F","N"]')
    assert (real.action == "HOLD").all() and (real.difference == 0).all()


def test_chain_ledger():
    d = pd.read_parquet(M / "daily.parquet")
    for _, x in d.groupby("policy"):
        peak = x.end_value.cummax().clip(lower=0)
        assert ((x.drawdown + 1e-7) >= (peak - x.end_value)).all()
    v = pd.read_csv(C / "sequentiel.csv")
    assert v.ledger_error.max() < 1e-6
    assert not v.loc[~v.reverse_enabled, "inversions"].sum()
    assert len(v) == 48
    q = pd.read_parquet(A / "sequential/samples.parquet")
    assert q.exit_reason.eq("gap").sum() == 125 and len(q) == 661
    for _, g in q.groupby(["policy", "basket_id"]):
        assert abs(g.hold.sum() + g.opening_net.iloc[0] - g.final_net.iloc[-1]) < 1e-6
    z = json.loads((A / "sequential/irl_recovery.json").read_text())
    assert z["source"] == "synthetic_test" and z["test"] == 500
