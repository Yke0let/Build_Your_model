import numpy as np
import pandas as pd
import pytest

from vol25.sim import ENTRIES, diagnostics, simulate


def flat(n=24):
    return pd.DataFrame(
        {
            "time": np.arange(n) * 60,
            "open": 100.0,
            "high": 100.0,
            "low": 100.0,
            "close": 100.0,
            "spread": 5,
        }
    )


def test_both_hit_and_ticks():
    d = flat()
    d.loc[2, ["high", "low"]] = 103.0, 98.0
    for sign in (1, -1):
        args = d, np.full(len(d), sign), np.ones(len(d))
        bad = simulate(*args)
        good = simulate(*args, optimistic=True)
        assert bad.net.iloc[0] == pytest.approx(-1.1)
        assert good.net.iloc[0] == pytest.approx(1.9)
        assert bad.ambiguous.iloc[0]
        ticks = pd.DataFrame(
            {"time": [120, 121, 122], "bid": [100.0, 102.0, 98.0], "ask": [100.0, 102.0, 98.0]}
        )
        exact = simulate(*args, ticks=ticks)
        assert exact.resolved_by_ticks.iloc[0] and not exact.ambiguous.iloc[0]
        assert exact.reason.iloc[0] == ("target" if sign == 1 else "stop")


def test_native_spread_and_constraints():
    d = flat()
    for sign in (1, -1):
        args = d, np.full(len(d), sign), np.ones(len(d))
        tr = simulate(
            *args,
            cost=0.0,
            point_size=0.01,
            slippage=0.02,
            holding=0.01,
            commission=0.04,
            horizon=2,
            size=0.91,
            size_step=0.2,
        )
        assert tr["size"].iloc[0] == pytest.approx(0.8)
        assert (tr.fill_time > tr.decision_time).all()
        assert tr.gross.iloc[0] == pytest.approx(0)
        assert tr.net.iloc[0] == pytest.approx(-0.8 * (0.05 + 0.04 + 0.02 + 0.04))
        with pytest.raises(ValueError):
            simulate(*args, cost=0.1, point_size=0.01)
        with pytest.raises(ValueError):
            simulate(*args, size=0.01, min_size=0.1)
        assert simulate(*args, rejected=np.ones(len(d), bool)).empty


@pytest.mark.parametrize("entry", ENTRIES)
def test_exact_fast_parity(entry):
    rng = np.random.default_rng(45)
    n = 1000
    values = rng.normal(size=(n, 8)).ravel().cumsum().reshape(n, -1) + 200
    d = pd.DataFrame(
        {
            "time": np.arange(n) * 60,
            "open": values[:, 0],
            "close": values[:, -1],
            "high": values.max(1),
            "low": values.min(1),
        }
    )
    d.loc[230:, "time"] += 120
    sig = rng.integers(-1, 2, n)
    args = d, sig, np.full(n, 5.0)
    a = simulate(*args, entry=entry)
    b = simulate(*args, entry=entry, fast=False)
    pd.testing.assert_frame_equal(a, b, check_exact=True)
    assert a.attrs == b.attrs
    if entry == "abstain":
        assert diagnostics(a, len(d))["expectancy"] is None
    else:
        assert len(a) > 0 and (a.exit_time > a.fill_time).all()


def test_pullback_ambiguity():
    d = flat()
    d.loc[2, ["high", "low"]] = 103.0, 99.7
    args = d, np.ones(len(d)), np.ones(len(d))
    a = simulate(*args, entry="pullback", horizon=1)
    b = simulate(*args, entry="pullback", horizon=1, optimistic=True)
    assert a.ambiguous.iloc[0] and a.net.iloc[0] < b.net.iloc[0]
    assert a.entry_price.iloc[0] == pytest.approx(99.75)


def test_no_gap_interpolation():
    d = flat()
    d.loc[4:, "time"] += 60
    tr = simulate(d, np.ones(len(d)), np.ones(len(d)))
    assert tr.reason.iloc[0] == "incident" and tr.exit_time.iloc[0] == 240


@pytest.mark.parametrize("side", [-1, 1])
def test_limit_rounding_never_crosses(side):
    df = flat()
    df.loc[2, ["high", "low"]] = [101.0, 99.0]
    tr = simulate(
        df, np.full(len(df), side), np.ones(len(df)), entry="pullback", tick=0.2, pullback=0.25
    )
    assert tr.entry_price.iloc[0] == pytest.approx(100.0 - side * 0.4)
